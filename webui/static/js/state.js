/**
 * Shared application state, pure formatting utilities, DOM helpers, and
 * cross-module hook registry (avoids circular imports between feature modules).
 */

export const $ = (id) => document.getElementById(id);

export const state = {
  env: null,
  schema: null,
  view: "quantize",
  running: false,
  runningKind: null, // "quantize" | "compare"
  qSaving: false,
  qValidating: false,
  refreshingModels: false,
  configs: [],
  models: [],
  clips: [],
  vaes: [],
  prompts: [],
  samplesList: [],
  modelAssets: { exact: {}, families: {} },
  qRuntimeAssets: null,
  qRuntimeAssetsDismissed: false,
  qBestCached: null,
  activePromptFile: "default-64.txt",
  promptDirty: false,
  qSelectedModel: "",
  qHessianStatus: null,
  qTimeEst: null,
  modelLayers: null,
  layerCache: new Map(),
  qLastBuild: null,
  qRightTab: "editor", // "editor" | "prompts" | "output"
  qCfgMode: "gui",     // "gui" | "raw"
  qMediaType: "image", // "image" | "video"
  cmpCandidates: [],
  cmpInputs: [],         // ordered list of selected sample spec names (1..N)
  cmpActiveSpec: "",     // sample spec name currently open in the right-pane editor
  cmpSpecCache: new Map(), // specName -> { obj, text, dirty, parseErr }
  cmpSampleFilter: "",
  cmpTimeEst: null,
  cmpCustomSelected: null, // Set<string> of `${specName}\0${sampleName}` when order === "custom", else null
  cmpRandomSelected: null, // Set<string> of `${specName}\0${sampleName}` resolved from preview when order === "random"
  cmpModelHints: null,
  cmpDetectedLoaders: null,
  cmpRightTab: "editor",
  cmpSpecMode: "gui",  // "gui" | "raw"
  cmpMediaType: "image", // "image" | "video"
  cmpSizeMode: "buckets", // "buckets" | "fixed"
  cmpAspectRatios: ["1:1"],
  cmpResolutionMultiple: 64,
  inspector: {
    ref: "",
    candidates: [],   // array of model paths (1..N)
    result: null,     // last /api/model-compare/inspect response
    selected: null,   // layer name shown in the detail drawer
    metrics: null,    // Phase 2: {byLayer, byModel} merged weight-analysis results
    resultId: null,   // Phase 2: last compare-weights result id
    allTensors: false,
    detectedLoaders: null,
  },
  patch: {
    src: "",
    donor: "",
    bundle: "",
    ops: [],
    activeOpIdx: -1,
    info: null,       // last /api/patch/inspect response
    plan: null,       // last /api/patch/preview response
    selected: null,   // layer name shown in detail drawer
    lastSaved: null,  // {src, dstPath, dstNorm}
  },
  plan: {
    resultId: null,
    data: null,
    modelPath: "",
    savedNames: {},
  },
  sampleSpec: null,
  sampleDirty: false,
  sampleParseErr: null,
  cfgInfo: null,
  cfgObj: null,
  cfgDirty: false,
  cfgDumpPending: false,
  runs: [],
  checkedRuns: new Set(),
  runCache: new Map(),
  selectRunSeq: 0,
  abLoadSeq: 0,
  selectedRun: null,
  selectedResult: null,
  lastRunCmd: "",
  lastLogTail: [],
  cmpLastFinishedRun: null,
  ab: {
    view: "overview", // "overview" | "compare"
    mode: "split",    // "split" | "side" | "diff"
    fullscreen: false,
    fitMode: true,
    scale: 1.0,       // true 1:1 natural pixel ratio
    panX: 0,
    panY: 0,
    spaceDown: false,
    panning: false,
    panStartX: 0,
    panStartY: 0,
    panOrigX: 0,
    panOrigY: 0,
    splitPct: 50,
    sample: "",
    modelA: "",
    modelB: "",
    step: null,
    frame: null,
    mediaMode: "video", // "video" | "frames"
    playing: false,
    playSpeed: 1.0,
    audioSource: "a",   // "a" | "b" | "mute"
    lastAudioSide: "a",
    dragging: false,
  },
};

/**
 * Cross-module callbacks registered once during `main.js` boot so feature
 * modules (`quantize.js`, `compare.js`, `results.js`, `jobs.js`, `modals.js`)
 * stay cleanly decoupled.
 */
export const hooks = {
  showView: () => {},
  showQuantizeRightTab: () => {},
  showCompareRightTab: () => {},
  updateQuantizeUI: () => {},
  updateCompareUI: () => {},
  loadModels: async () => {},
  loadCompareRuns: async () => {},
  selectCompareRun: async () => {},
  refreshHessiansBadge: async () => {},
  openHessianModal: async () => {},
  refreshModelAssets: async () => {},
  refreshCompareCacheBadge: async () => {},
  openCompareCacheModal: async () => {},
  checkHessianCache: async () => {},
  inspectorMetricsReady: async () => {},
  updateInspectorUI: () => {},
  restoreInspectorSelection: () => {},
  openInInspector: () => {},
  updatePatchUI: () => {},
  openInPatch: () => {},
  openConfigInQuantize: async () => {},
  openAutoPlanModal: () => {},
  updatePlanUI: () => {},
  onPlanJobDone: async () => {},
  refreshPlanBundles: () => {},
  renderConfigSelect: () => {},
  refreshPatchBundles: async () => {},
  handoffToCompare: () => {},
  loadResultIntoCompare: async () => {},
  pauseABPlayback: () => {},
};

// ---------------------------------------------------------------------------
// Formatting & parsing helpers
// ---------------------------------------------------------------------------
export const esc = (s) =>
  String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

export const isNil = (v) => v === null || v === undefined || !Number.isFinite(Number(v));
export const fix = (v, d = 2) => (isNil(v) ? "–" : Number(v).toFixed(d));
export const sci = (v) => (isNil(v) ? "–" : Number(v).toExponential(2).replace(/e([+-])(\d)$/, "e$10$2"));
export function fmtCompactNum(v, decimals = 4) {
  if (isNil(v)) return "–";
  const n = Number(v);
  const a = Math.abs(n);
  if (a !== 0 && (a < 1e-3 || a >= 1e4)) return n.toExponential(Math.min(3, Math.max(2, decimals - 2)));
  const factor = 10 ** decimals;
  return String(Math.round(n * factor) / factor);
}

export function fmtDur(sec) {
  if (isNil(sec) || sec < 0) return "–";
  const s = Math.round(Number(sec));
  if (s < 60) return `${Number(sec).toFixed(1)}s`;
  const m = Math.floor(s / 60);
  const r = s % 60;
  if (m < 60) return `${m}m ${String(r).padStart(2, "0")}s`;
  const h = Math.floor(m / 60);
  return `${h}h ${m % 60}m`;
}

export function fmtGiB(bytes) {
  if (isNil(bytes) || bytes <= 0) return "–";
  return `${(Number(bytes) / (1024 ** 3)).toFixed(2)} GiB`;
}

export function fmtBytes(bytes) {
  const b = Number(bytes || 0);
  if (!Number.isFinite(b) || b <= 0) return "0 B";
  if (b >= 1024 ** 3) return `${(b / (1024 ** 3)).toFixed(2)} GiB`;
  if (b >= 1024 ** 2) return `${(b / (1024 ** 2)).toFixed(1)} MiB`;
  if (b >= 1024) return `${(b / 1024).toFixed(1)} KiB`;
  return `${b} B`;
}

export function stepOf(filename) {
  const m = /s(\d+)(?:__f\d+)?\.(?:png|webp)$/i.exec(String(filename || ""));
  return m ? Number(m[1]) : -1;
}

export function frameOf(filename) {
  const m = /__f(\d+)\.(?:png|webp)$/i.exec(String(filename || ""));
  return m ? Number(m[1]) : null;
}

// ---------------------------------------------------------------------------
// Shared DOM helpers
// ---------------------------------------------------------------------------
export function isUserAsset(name) {
  return String(name || "").replace(/\\/g, "/").startsWith("user/");
}

export function stripUserPrefix(name) {
  const s = String(name || "").replace(/\\/g, "/");
  return s.startsWith("user/") ? s.slice(5) : s;
}

export function fillGroupedAssetSelect(sel, items, { preserveValue = true, labelFn = null } = {}) {
  const prev = preserveValue ? sel.value : "";
  sel.innerHTML = "";
  const userItems = [];
  const presetItems = [];
  for (const it of items || []) {
    const val = (it && typeof it === "object") ? (it.name ?? it.value ?? "") : String(it);
    if (!val) continue;
    if (isUserAsset(val)) userItems.push({ val, raw: it });
    else presetItems.push({ val, raw: it });
  }
  const addGroup = (label, list) => {
    if (!list.length) return;
    const og = document.createElement("optgroup");
    og.label = label;
    for (const { val, raw } of list) {
      const o = document.createElement("option");
      o.value = val;
      o.textContent = labelFn ? labelFn(val, raw) : stripUserPrefix(val);
      o.title = val;
      og.appendChild(o);
    }
    sel.appendChild(og);
  };
  addGroup("User", userItems);
  addGroup("Presets (read-only)", presetItems);
  if (preserveValue && prev && [...sel.options].some((o) => o.value === prev)) {
    sel.value = prev;
  }
}

export function fillSelectOptions(sel, items, { keepFirst = false, preserveValue = true } = {}) {
  const prev = preserveValue ? sel.value : "";
  const prevMulti = preserveValue && sel.multiple
    ? new Set([...sel.selectedOptions].map((o) => o.value))
    : null;
  const first = keepFirst ? sel.querySelector("option:first-child") : null;
  sel.innerHTML = "";
  if (first) sel.appendChild(first);
  for (const it of items || []) {
    const o = document.createElement("option");
    if (it && typeof it === "object") {
      o.value = it.path ?? it.value ?? "";
      o.textContent = it.name ?? it.label ?? o.value;
      if (it.path) o.title = it.path;
    } else {
      o.value = o.textContent = String(it);
    }
    if (prevMulti && prevMulti.has(o.value)) o.selected = true;
    sel.appendChild(o);
  }
  if (!sel.multiple && preserveValue && prev && [...sel.options].some((o) => o.value === prev)) {
    sel.value = prev;
  }
}

/**
 * Populate a model `<select>` with a leading empty option and preserve *currentVal*
 * even when the active search filter hides it from *filtered*.
 */
export function fillModelSelect(sel, filtered, currentVal, { emptyLabel = "(none)", allModels = null } = {}) {
  const want = String(currentVal || "");
  sel.innerHTML = "";
  const o0 = document.createElement("option");
  o0.value = "";
  o0.textContent = emptyLabel;
  sel.appendChild(o0);
  const seen = new Set();
  for (const m of filtered || []) {
    seen.add(m.path);
    const o = document.createElement("option");
    o.value = m.path;
    o.textContent = m.name;
    o.title = m.path;
    sel.appendChild(o);
  }
  if (want && !seen.has(want)) {
    const known = (allModels || []).find((m) => m.path === want);
    const o = document.createElement("option");
    o.value = want;
    o.textContent = known ? known.name : want.split(/[\\/]/).pop();
    o.title = want;
    sel.insertBefore(o, o0.nextSibling);
  }
  sel.value = want;
}

export function fillNamedFileSelect(sel, items, currentVal, emptyLabel = "(none)") {
  const val = String(currentVal || "").trim();
  sel.innerHTML = "";
  const opt0 = document.createElement("option");
  opt0.value = "";
  opt0.textContent = emptyLabel;
  sel.appendChild(opt0);

  const names = new Set();
  for (const it of items || []) {
    const n = (it && typeof it === "object") ? it.name : String(it);
    if (!n || names.has(n)) continue;
    names.add(n);
    const o = document.createElement("option");
    o.value = n;
    o.textContent = n;
    if (it && it.path) o.title = it.path;
    sel.appendChild(o);
  }
  if (val && !names.has(val)) {
    const custom = document.createElement("option");
    custom.value = val;
    custom.textContent = `${val} (custom)`;
    sel.insertBefore(custom, sel.children[1] || null);
  }
  sel.value = val;
}

const _MODEL_EXT_RE = /\.(safetensors|sft|gguf|ckpt|pt|pth|bin)$/i;
const _QUANT_TAIL_RE = /[-_.](?:int[48]|nvfp4|mxfp8|fp[48]|fp16|fp32|bf16|e4m3(?:fn)?|e5m2|w[3456]a[48](?:_int8)?|asym_w4a8(?:_int8)?|convrot(?:_w4a4)?|ldlq\w*|gptq\w*|gptaq\w*|rtn\w*|mixed\w*|mse|amax|awq|q[2-8]_[0k]\w*|iq[1-4]_\w+)(?:[-_.].*)?$/i;
const _VER_TAIL_RE = /[-_.](?:v\d+(?:\.\d+)*[a-z]?|\d+\.\d+[a-z]?|r\d+|beta\d*|alpha\d*|rc\d*)$/i;
const _GENERIC_FAMILIES = new Set([
  "model", "models", "unet", "dit", "base", "test", "final", "quant", "quantized",
  "flux", "sd", "sdxl", "lora", "clip", "vae", "image", "video",
]);

function _basenameOf(p) {
  return String(p || "").trim().replace(/\\/g, "/").split("/").pop() || "";
}

export function modelFamilyKeysClient(filename) {
  const base = _basenameOf(filename);
  if (!base) return [];
  const stem = base.replace(_MODEL_EXT_RE, "").trim().toLowerCase();
  if (!stem) return [];
  let cleaned = stem;
  for (let i = 0; i < 4; i++) {
    let nxt = cleaned.replace(_QUANT_TAIL_RE, "").replace(/^[-_. ]+|[-_. ]+$/g, "");
    nxt = nxt.replace(_VER_TAIL_RE, "").replace(/^[-_. ]+|[-_. ]+$/g, "");
    if (!nxt || nxt === cleaned) break;
    cleaned = nxt;
  }
  const keys = [];
  const add = (k) => {
    const t = String(k || "").replace(/^[-_. ]+|[-_. ]+$/g, "");
    if (t.length >= 3 && !_GENERIC_FAMILIES.has(t) && !keys.includes(t)) keys.push(t);
  };
  add(cleaned);
  const parts = cleaned.split(/([-_])/);
  if (parts.length >= 3) add(parts.slice(0, -2).join(""));
  return keys;
}

export function resolveAssetInList(nameOrPath, items) {
  const want = String(nameOrPath || "").trim().replace(/\\/g, "/");
  if (!want || !Array.isArray(items) || !items.length) return "";
  const wantBase = _basenameOf(want);
  for (const it of items) {
    const n = (it && typeof it === "object") ? String(it.name || "") : String(it || "");
    const p = (it && typeof it === "object") ? String(it.path || "") : "";
    if (n === want || (p && p.replace(/\\/g, "/") === want)) return n;
  }
  for (const it of items) {
    const n = (it && typeof it === "object") ? String(it.name || "") : String(it || "");
    if (n && _basenameOf(n) === wantBase) return n;
  }
  return "";
}

/**
 * Look up remembered `{clip, clip_type, vae}` for a model checkpoint (exact match
 * first, then sibling model-family fallback), filtered to currently installed files.
 */
export function lookupModelAssets(modelPathOrName) {
  const mk = _basenameOf(modelPathOrName);
  if (!mk) return null;
  const store = state.modelAssets || {};
  const exactMap = store.exact || {};
  const famMap = store.families || {};

  let raw = null;
  let matchKind = "exact";
  let fromModel = mk;
  if (exactMap[mk]) {
    raw = exactMap[mk];
  } else {
    for (const fk of modelFamilyKeysClient(mk)) {
      if (famMap[fk]) {
        raw = famMap[fk];
        matchKind = "family";
        fromModel = raw.from_model || fk;
        break;
      }
    }
  }
  if (!raw) return null;
  const clip = resolveAssetInList(raw.clip, state.clips);
  const vae = resolveAssetInList(raw.vae, state.vaes);
  const validTypes = new Set((state.schema && state.schema.clip_types) || []);
  const rawType = String(raw.clip_type || "").trim();
  const clipType = rawType && (!validTypes.size || validTypes.has(rawType)) ? rawType : "";
  if (!clip && !vae) return null;
  return {
    clip,
    clip_type: clip ? clipType : "",
    vae,
    matchKind,
    from_model: fromModel,
    source: raw.source || "saved",
  };
}

/**
 * Format human-readable label and tooltip summary for a remembered model-asset record.
 */
export function formatAssetMemoryMeta(mem) {
  if (!mem) return { label: "", summary: "", via: "" };
  const label = mem.matchKind === "exact" ? "✓ remembered" : "✦ matched";
  const summary = [
    mem.clip && `CLIP: ${mem.clip}`,
    mem.clip_type && `type: ${mem.clip_type}`,
    mem.vae && `VAE: ${mem.vae}`,
  ].filter(Boolean).join(" · ");
  const via = mem.matchKind === "family" ? ` (from ${mem.from_model})` : "";
  return { label, summary, via };
}

/**
 * Show or hide a compact inline remembered-asset badge (`✓ remembered` / `✦ matched`).
 */
export function renderAssetMemoryBadge(badgeEl, mem, { note = "" } = {}) {
  if (!badgeEl) return;
  if (!mem) {
    badgeEl.classList.add("hidden");
    return;
  }
  const { label, summary, via } = formatAssetMemoryMeta(mem);
  badgeEl.textContent = label;
  badgeEl.title = `${summary}${via}${note ? `\n${note}` : ""}`;
  badgeEl.classList.remove("hidden");
}

/**
 * Populate CLIP / CLIP type / VAE `<select>` elements from a remembered-asset record.
 * Returns true if at least one control was updated.
 */
export function applyAssetSelects({
  clipEl,
  clipTypeEl,
  vaeEl,
  mem,
  force = false,
  emptyClip = "(none)",
  emptyClipType = "(auto / default)",
  emptyVae = "(none)",
} = {}) {
  if (!mem) return false;
  const clipTypes = (state.schema && state.schema.clip_types) || [];
  let applied = false;
  if (mem.clip && clipEl && (force || !clipEl.value)) {
    fillNamedFileSelect(clipEl, state.clips || [], mem.clip, emptyClip);
    if (clipTypeEl) fillNamedFileSelect(clipTypeEl, clipTypes, mem.clip_type || "", emptyClipType);
    applied = true;
  } else if (mem.clip_type && clipTypeEl && !clipTypeEl.value) {
    fillNamedFileSelect(clipTypeEl, clipTypes, mem.clip_type, emptyClipType);
    applied = true;
  }
  if (mem.vae && vaeEl && (force || !vaeEl.value)) {
    fillNamedFileSelect(vaeEl, state.vaes || [], mem.vae, emptyVae);
    applied = true;
  }
  return applied;
}

/**
 * Persist `<details>` drawer open/closed state in `localStorage`.
 */
export function bindPersistentDrawer(drawerEl, storageKey, defaultOpen = false) {
  if (!drawerEl) return;
  try {
    const saved = localStorage.getItem(storageKey);
    drawerEl.open = saved === null ? Boolean(defaultOpen) : saved === "1";
  } catch (_) {
    drawerEl.open = Boolean(defaultOpen);
  }
  drawerEl.addEventListener("toggle", () => {
    try {
      localStorage.setItem(storageKey, drawerEl.open ? "1" : "0");
    } catch (_) {}
  });
}

export function renderPreflight(box, errs, warns, okText) {
  if (errs.length) {
    box.className = "preflight err";
    box.innerHTML = `<strong>Pre-flight check (${errs.length} issue${errs.length > 1 ? "s" : ""})</strong><ul>` +
      errs.map((e) => `<li>${esc(e)}</li>`).join("") + "</ul>";
  } else if (warns.length) {
    box.className = "preflight warn";
    box.innerHTML = `<strong>Ready with note${warns.length > 1 ? "s" : ""}</strong><ul>` +
      warns.map((w) => `<li>${esc(w)}</li>`).join("") + "</ul>";
  } else {
    box.className = "preflight ok";
    box.innerHTML = `<strong>✓ ${esc(okText)}</strong>`;
  }
}

export function renderTimeEstBox(box, timing) {
  if (!box) return;
  if (!timing || !timing.display) {
    box.classList.add("hidden");
    box.innerHTML = "";
    return;
  }
  const conf = String(timing.confidence || "rough");
  const isSlow = Boolean(timing.slow);
  const pillCls = isSlow ? "warn" : (conf === "calibrated" ? "ok" : "cyan");
  const confTag = conf === "calibrated" ? "calibrated" : (conf === "partial" ? "partial hist" : "rough est");
  const stages = (timing.stages || [])
    .filter((s) => Number(s.mid_s || 0) >= 0.4)
    .map((s) => `${s.label || s.name}: ${s.display}${s.detail ? ` (${s.detail})` : ""}`);
  const cacheBit = (timing.total_pairs > 0 && timing.cache_hits !== undefined)
    ? `<span class="pill${timing.cache_hits === timing.total_pairs ? " ok" : ""}">${timing.cache_hits}/${timing.total_pairs} cached</span>`
    : "";
  const slowTag = isSlow ? `<span class="pill warn" title="Estimated to take noticeable time">slow op</span>` : "";
  const noteLines = (timing.notes || []).slice(0, 2)
    .map((n) => `<div class="time-est-note">• ${esc(n)}</div>`)
    .join("");
  box.className = `time-est-box${isSlow ? " slow" : ""}`;
  box.title = timing.source ? `Basis: ${timing.source}` : "";
  box.innerHTML =
    `<div class="time-est-head">` +
      `<span class="pill ${pillCls}">⏱ Est. ${esc(timing.display)}</span>` +
      `${slowTag}${cacheBit}` +
      `<span class="hint">${esc(confTag)}</span>` +
    `</div>` +
    (stages.length ? `<div class="time-est-stages">${esc(stages.join(" · "))}</div>` : "") +
    noteLines;
}

// ---------------------------------------------------------------------------
// Console output helpers
// ---------------------------------------------------------------------------
const stickMap = { quantize: true, compare: true, "weight-compare": true, patch: true, plan: true };

export function bindConsoleScroll(el, key) {
  el.addEventListener("scroll", () => {
    stickMap[key] = el.scrollHeight - el.scrollTop - el.clientHeight < 40;
  });
}

export function appendLog(kind, text, cls = "", { replace = false } = {}) {
  const box =
    kind === "compare"
      ? $("cmpConsole")
      : kind === "weight-compare"
        ? $("insConsole")
        : kind === "patch"
          ? $("patchConsole")
          : kind === "plan"
            ? $("planConsole")
            : $("console");
  let lineCls = cls;
  if (!lineCls) {
    if (/^(error:|traceback|.*Error:)/i.test(text)) lineCls = "err";
    else if (/^\s*(warning:|note:|fallbacks?:)/i.test(text)) lineCls = "warn";
  }
  if (replace && box.lastElementChild) {
    box.lastElementChild.className = "ln " + lineCls;
    box.lastElementChild.textContent = text;
    if (stickMap[kind]) box.scrollTop = box.scrollHeight;
    return;
  }
  const div = document.createElement("div");
  div.className = "ln " + lineCls;
  div.textContent = text;
  box.appendChild(div);
  if (box.childElementCount > 3000) box.removeChild(box.firstChild);
  if (stickMap[kind]) box.scrollTop = box.scrollHeight;
}

/**
 * Copy text to clipboard (modern Clipboard API with execCommand fallback for HTTP localhost).
 * Returns true if copied directly, false if caller should show manual copy fallback modal.
 */
export async function copyTextToClipboard(text) {
  if (navigator.clipboard && window.isSecureContext) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch (_) {}
  }
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    ta.style.left = "-9999px";
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(ta);
    return Boolean(ok);
  } catch (_) {
    return false;
  }
}

// ---------------------------------------------------------------------------
// Shared resolution & aspect-ratio chip control (Config Editor + Auto-Plan)
// ---------------------------------------------------------------------------
export const DEFAULT_RATIO_PRESETS = ["1:1", "2:3", "3:2", "4:3", "3:4", "16:9", "9:16"];

export function parseResolutionInput(raw) {
  if (Array.isArray(raw)) {
    const out = [];
    for (const x of raw) {
      const n = Number(x);
      if (!Number.isInteger(n) || n < 16) return null;
      if (!out.includes(n)) out.push(n);
    }
    return out.length ? out : null;
  }
  const s = String(raw ?? "").trim();
  if (!s) return [1024];
  const parts = s.split(",").map((p) => p.trim()).filter(Boolean);
  if (!parts.length) return [1024];
  const out = [];
  for (const p of parts) {
    if (!/^\d+$/.test(p)) return null;
    const n = Number.parseInt(p, 10);
    if (n < 16) return null;
    if (!out.includes(n)) out.push(n);
  }
  return out;
}

export function normalizeRatiosClient(raw) {
  const arr = Array.isArray(raw) ? raw : (typeof raw === "string" ? raw.split(",") : []);
  const out = [];
  for (const item of arr) {
    const t = String(item || "").trim();
    const m = /^(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)$/.exec(t);
    if (!m) continue;
    const a = Number(m[1]);
    const b = Number(m[2]);
    if (!(a > 0 && b > 0)) continue;
    const canon = a === b ? "1:1" : `${Number.isInteger(a) ? a : a}:${Number.isInteger(b) ? b : b}`;
    if (!out.includes(canon)) out.push(canon);
  }
  return out.length ? out : ["1:1"];
}

export const VALID_RESOLUTION_MULTIPLES = [16, 32, 64];

export function normalizeResolutionMultipleClient(raw) {
  const n = Number(raw);
  return VALID_RESOLUTION_MULTIPLES.includes(n) ? n : 64;
}

export function computeClientBuckets(resList, ratios, multiple = 64) {
  const mult = normalizeResolutionMultipleClient(multiple);
  const buckets = [];
  const seen = new Set();
  for (const r of resList) {
    const step = r >= 128 ? mult : Math.min(mult, 16);
    for (const ratio of ratios) {
      const m = /^(\d+(?:\.\d+)?):(\d+(?:\.\d+)?)$/.exec(ratio);
      if (!m) continue;
      const a = Number(m[1]);
      const b = Number(m[2]);
      let w = r;
      let h = r;
      if (a !== b) {
        const sc = Math.sqrt(a / b);
        w = Math.max(step, Math.round((r * sc) / step) * step);
        h = Math.max(step, Math.round((r / sc) / step) * step);
      }
      const key = `${w}x${h}`;
      if (!seen.has(key)) {
        seen.add(key);
        buckets.push([w, h]);
      }
    }
  }
  return buckets.length ? buckets : [[1024, 1024]];
}

export function renderRatioChipsControl(box, previewEl, {
  ratios,
  resolution,
  multiple = 64,
  promptCount = 0,
  onChange = null,
  multipleBox = null,
  onMultipleChange = null,
} = {}) {
  if (!box) return;
  const presets = (state.schema && state.schema.aspect_ratio_presets) || DEFAULT_RATIO_PRESETS;
  const active = normalizeRatiosClient(ratios);
  const mult = normalizeResolutionMultipleClient(multiple);
  const hasNonSquare = active.some((r) => r !== "1:1");
  const allRatios = [...presets];
  for (const r of active) {
    if (!allRatios.includes(r)) allRatios.push(r);
  }
  box.innerHTML = allRatios.map((r) => {
    const on = active.includes(r);
    return `<button type="button" class="ratio-chip${on ? " active" : ""}" data-ratio="${esc(r)}">${esc(r)}</button>`;
  }).join("");

  if (typeof onChange === "function") {
    box.querySelectorAll(".ratio-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        const r = btn.dataset.ratio;
        let next;
        if (active.includes(r)) {
          if (active.length <= 1) return; // keep at least one ratio active
          next = active.filter((x) => x !== r);
        } else {
          next = [...active, r];
        }
        next.sort((a, b) => {
          const ia = allRatios.indexOf(a);
          const ib = allRatios.indexOf(b);
          return (ia < 0 ? 999 : ia) - (ib < 0 ? 999 : ib);
        });
        onChange(next);
      });
    });
  }

  if (multipleBox) {
    const tip = "Bucket pixel alignment multiple — 16px: Flux.1/Wan2.1/Anima/SD3 · 32px: MiniMax H3/Flux.2/Wan2.2/LTX · 64px: SDXL/universal safest default";
    multipleBox.innerHTML =
      `<span class="ratio-lbl" title="${esc(tip)}">Align</span>` +
      `<div class="seg-toggle bucket-mult-seg" role="radiogroup" aria-label="Resolution bucket alignment" title="${esc(tip)}">` +
      VALID_RESOLUTION_MULTIPLES.map((m) => {
        const on = mult === m;
        return `<button type="button" class="xs${on ? " active-toggle" : ""}" data-mult="${m}" role="radio" aria-checked="${on}">${m}</button>`;
      }).join("") +
      `</div>`;
    multipleBox.classList.toggle("dimmed", !hasNonSquare);
    if (typeof onMultipleChange === "function") {
      multipleBox.querySelectorAll("button[data-mult]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const next = normalizeResolutionMultipleClient(btn.dataset.mult);
          if (next !== mult) onMultipleChange(next);
        });
      });
    }
  }

  if (previewEl) {
    const resList = parseResolutionInput(resolution);
    if (!resList) {
      previewEl.textContent = "invalid resolution (enter int >= 16, e.g. 1024 or 1024, 1536)";
      return;
    }
    const buckets = computeClientBuckets(resList, active, mult);
    if (buckets.length === 1 && buckets[0][0] === buckets[0][1]) {
      previewEl.textContent = "";
      return;
    }
    const mTag = mult !== 64 ? ` · ×${mult}` : "";
    if (promptCount > 0) {
      const counts = new Map(buckets.map(([w, h]) => [`${w}x${h}`, 0]));
      const b = buckets.length;
      for (let i = 0; i < promptCount; i++) {
        const [w, h] = buckets[(i + Math.floor(i / b)) % b];
        const k = `${w}x${h}`;
        counts.set(k, (counts.get(k) || 0) + 1);
      }
      const parts = buckets
        .map(([w, h]) => `${w}×${h} (${counts.get(`${w}x${h}`) || 0})`)
        .filter((x) => !x.endsWith("(0)"));
      previewEl.textContent = `${buckets.length} buckets (${promptCount}p${mTag}): ${parts.join(", ")}`;
    } else {
      previewEl.textContent = `${buckets.length} buckets${mTag}: ${buckets.map(([w, h]) => `${w}×${h}`).join(", ")}`;
    }
  }
}

// ---------------------------------------------------------------------------
// Reusable Autocomplete Combobox (plain <input> when options empty; dropdown +
// live substring autocomplete when ComfyUI options are available)
// ---------------------------------------------------------------------------
export function attachAutocompleteCombo(inputEl, getOptions, { title = "Show ComfyUI options" } = {}) {
  if (!inputEl) return null;
  if (inputEl._acCombo) {
    inputEl._acCombo.setProvider(getOptions);
    inputEl._acCombo.sync();
    return inputEl._acCombo;
  }

  let provider = getOptions;
  const wrap = document.createElement("div");
  wrap.className = "combo-wrap combo-plain";
  inputEl.parentNode.insertBefore(wrap, inputEl);
  wrap.appendChild(inputEl);

  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "xs combo-btn hidden";
  btn.tabIndex = -1;
  btn.title = title;
  btn.setAttribute("aria-label", title);
  btn.textContent = "▾";
  wrap.appendChild(btn);

  const menu = document.createElement("div");
  menu.className = "combo-menu combo-menu-ac hidden";
  menu.setAttribute("role", "listbox");
  menu.addEventListener("mousedown", (e) => {
    // Keep input focused when dragging the scrollbar or clicking inside the menu.
    e.preventDefault();
  });
  wrap.appendChild(menu);

  let visibleItems = [];
  let focusIdx = -1;

  const getList = () => {
    const raw = typeof provider === "function" ? provider() : provider;
    return Array.isArray(raw) ? raw.map((x) => String(x)).filter(Boolean) : [];
  };

  const close = () => {
    menu.classList.add("hidden");
    focusIdx = -1;
  };

  const sync = () => {
    const opts = getList();
    const hasOpts = opts.length > 0;
    btn.classList.toggle("hidden", !hasOpts);
    wrap.classList.toggle("combo-plain", !hasOpts);
    if (hasOpts) inputEl.setAttribute("autocomplete", "off");
    if (!hasOpts) close();
  };

  const selectValue = (val) => {
    inputEl.value = val;
    close();
    inputEl.dispatchEvent(new Event("input", { bubbles: true }));
    inputEl.dispatchEvent(new Event("change", { bubbles: true }));
  };

  const updateKbHighlight = () => {
    const btns = menu.querySelectorAll(".combo-opt");
    btns.forEach((b, i) => {
      const on = i === focusIdx;
      b.classList.toggle("kb-focus", on);
      if (on) b.scrollIntoView({ block: "nearest" });
    });
  };

  const positionMenu = () => {
    const rect = wrap.getBoundingClientRect();
    const spaceRight = window.innerWidth - rect.left;
    const spaceBelow = window.innerHeight - rect.bottom;
    menu.classList.toggle("align-right", spaceRight < 260 && rect.right > 260);
    menu.classList.toggle("open-up", spaceBelow < 230 && rect.top > 240);
  };

  const renderMenu = ({ filter = false } = {}) => {
    const opts = getList();
    if (!opts.length) {
      close();
      return;
    }
    const cur = inputEl.value.trim();
    const q = cur.toLowerCase();
    let list = opts;
    if (filter && q) {
      const pref = [];
      const sub = [];
      for (const item of opts) {
        const lo = item.toLowerCase();
        if (lo.startsWith(q)) pref.push(item);
        else if (lo.includes(q)) sub.push(item);
      }
      list = [...pref, ...sub];
    }
    visibleItems = list;
    if (!list.length) {
      focusIdx = -1;
      menu.innerHTML = `<div class="combo-empty">No matching ComfyUI option (custom value allowed)</div>`;
    } else {
      focusIdx = filter && q ? 0 : -1;
      menu.innerHTML = list.map((item, idx) => {
        const act = item === cur ? " active" : "";
        const kb = idx === focusIdx ? " kb-focus" : "";
        return `<button type="button" class="combo-opt${act}${kb}" role="option" data-ac-idx="${idx}">${esc(item)}</button>`;
      }).join("");
      menu.querySelectorAll(".combo-opt").forEach((optBtn) => {
        optBtn.addEventListener("mousedown", (e) => {
          e.preventDefault();
          const idx = Number(optBtn.dataset.acIdx);
          if (Number.isInteger(idx) && visibleItems[idx] !== undefined) {
            selectValue(visibleItems[idx]);
          }
        });
      });
    }
    positionMenu();
    menu.classList.remove("hidden");
    const activeEl = menu.querySelector(".combo-opt.active");
    if (activeEl && !filter) activeEl.scrollIntoView({ block: "nearest" });
  };

  btn.addEventListener("mousedown", (e) => {
    e.preventDefault();
    if (inputEl.disabled) return;
    if (!menu.classList.contains("hidden")) {
      close();
    } else {
      inputEl.focus();
      renderMenu({ filter: false });
    }
  });

  inputEl.addEventListener("focus", () => {
    const opts = getList();
    if (!opts.length || inputEl.disabled) return;
    const cur = inputEl.value.trim();
    // If empty or already a known option, show full list so switching is 1 click;
    // otherwise filter to matching suggestions.
    renderMenu({ filter: Boolean(cur) && !opts.includes(cur) });
  });

  inputEl.addEventListener("input", () => {
    if (!getList().length || inputEl.disabled) return;
    if (document.activeElement === inputEl) {
      renderMenu({ filter: true });
    }
  });

  inputEl.addEventListener("keydown", (e) => {
    const isOpen = !menu.classList.contains("hidden");
    if (e.key === "ArrowDown") {
      if (!getList().length) return;
      e.preventDefault();
      if (!isOpen) {
        renderMenu({ filter: false });
        focusIdx = visibleItems.length ? 0 : -1;
      } else if (visibleItems.length) {
        focusIdx = (focusIdx + 1) % visibleItems.length;
      }
      updateKbHighlight();
    } else if (e.key === "ArrowUp") {
      if (!getList().length) return;
      e.preventDefault();
      if (!isOpen) {
        renderMenu({ filter: false });
        focusIdx = visibleItems.length ? visibleItems.length - 1 : -1;
      } else if (visibleItems.length) {
        focusIdx = (focusIdx - 1 + visibleItems.length) % visibleItems.length;
      }
      updateKbHighlight();
    } else if (e.key === "Enter" && isOpen) {
      const pick = focusIdx >= 0 ? visibleItems[focusIdx] : (visibleItems.length === 1 ? visibleItems[0] : null);
      if (pick != null) {
        e.preventDefault();
        selectValue(pick);
      } else {
        close();
      }
    } else if (e.key === "Escape" && isOpen) {
      e.preventDefault();
      e.stopPropagation();
      close();
    } else if (e.key === "Tab" && isOpen) {
      close();
    }
  });

  inputEl.addEventListener("blur", () => {
    setTimeout(() => {
      if (!wrap.contains(document.activeElement)) close();
    }, 0);
  });

  document.addEventListener("pointerdown", (e) => {
    if (!menu.classList.contains("hidden") && !wrap.contains(e.target)) close();
  });

  const ctrl = {
    sync,
    close,
    setProvider(next) { provider = next; },
  };
  inputEl._acCombo = ctrl;
  sync();
  return ctrl;
}
