/**
 * Auto-Plan Mixed-Precision modal (Configure -> Live Progress -> Quality/Speed Comparison).
 *
 * Launches `main.py plan` via `/api/plan` (`JobManager` + SSE), renders side-by-side
 * Quality & Speed cards with stacked format bars and per-shape GPU timings, and lets
 * the user either load a generated YAML as an unsaved draft into Quantize Config Editor
 * or save directly to `user/configs/`.
 */
import { api } from "../api.js";
import {
  $, applyAssetSelects, esc, fillGroupedAssetSelect, fillModelSelect, fillNamedFileSelect,
  hooks, lookupModelAssets, normalizeRatiosClient, normalizeResolutionMultipleClient,
  parseResolutionInput, renderAssetMemoryBadge, renderPreflight, renderRatioChipsControl, state,
} from "./state.js";
import { handleCancel, runPlanJob } from "./jobs.js";
import { bindBackdropClose, showErrorModal } from "./modals.js";

let _viewMode = "config"; // "config" | "running" | "result"
let _bundles = [];
let _lastConfiguredModel = null;
let _planRatios = ["1:1"];
let _planResMultiple = 64;
let _planMediaType = "image"; // "image" | "video"
let _planPromptsAutoManaged = true;
const DEFAULT_PLAN_VIDEO_FRAMES = 120;
const _PLAN_AUTO_STORAGE_KEY = "dq_plan_algo_auto";

function _readPlanAlgoAutoPref() {
  try {
    const v = localStorage.getItem(_PLAN_AUTO_STORAGE_KEY);
    if (v === "0") return false;
    if (v === "1") return true;
  } catch (_) {}
  return true;
}

function _savePlanAlgoAutoPref(val) {
  try {
    localStorage.setItem(_PLAN_AUTO_STORAGE_KEY, val ? "1" : "0");
  } catch (_) {}
}

const _FMT_ORDER = ["bf16", "int8_tensorwise", "nvfp4", "convrot_w4a4"];
const _FMT_COLORS = {
  bf16: "var(--ok)",
  int8_tensorwise: "var(--accent)",
  nvfp4: "var(--violet)",
  convrot_w4a4: "var(--warn)",
};
const _FMT_LABELS = {
  bf16: "BF16",
  int8_tensorwise: "INT8",
  nvfp4: "NVFP4",
  convrot_w4a4: "W4A4",
};

function _modelStem(nameOrPath) {
  return String(nameOrPath || "model")
    .split(/[\\/]/).pop()
    .replace(/\.(safetensors|gguf|ckpt|pt|pth|bin)$/i, "")
    .replace(/[^a-zA-Z0-9._-]+/g, "_")
    .replace(/^_+|_+$/g, "") || "model";
}

function _uniqueUserConfigName(stem) {
  const existing = new Set(state.configs || []);
  let name = `${stem}.yaml`;
  if (!existing.has(`user/${name}`)) return name;
  for (let n = 2; n < 1000; n++) {
    const cand = `${stem}-${n}.yaml`;
    if (!existing.has(`user/${cand}`)) return cand;
  }
  return `${stem}-${Date.now()}.yaml`;
}

function _setModalMode(mode) {
  _viewMode = mode;
  const isCfg = mode === "config";
  const isRun = mode === "running";
  const isRes = mode === "result";

  $("planFormSection")?.classList.toggle("hidden", !isCfg);
  $("planRunSection")?.classList.toggle("hidden", isCfg);
  $("planResultSection")?.classList.toggle("hidden", !isRes);

  const logDetails = $("planLogDrawer");
  if (logDetails) {
    if (isRun) logDetails.open = true;
    else if (isRes) logDetails.open = false;
  }

  $("planRunBtn")?.classList.toggle("hidden", !isCfg);
  $("planCancelBtn")?.classList.toggle("hidden", !isRun);
  $("planBackBtn")?.classList.toggle("hidden", !isRes);
  if ($("planCancelBtn")) $("planCancelBtn").disabled = !(state.running && state.runningKind === "plan");

  const pill = $("planModePill");
  if (pill) {
    if (isRun) { pill.textContent = "running"; pill.className = "pill cyan"; }
    else if (isRes) { pill.textContent = "ready"; pill.className = "pill ok"; }
    else { pill.textContent = "GPU probe"; pill.className = "pill violet"; }
  }
  updatePlanUI();
}

function _applyRememberedPlanAssets(modelVal, { force = false } = {}) {
  const badge = $("planAssetMemBadge");
  const mem = modelVal ? lookupModelAssets(modelVal) : null;
  if (!mem || (!mem.clip && !mem.vae)) {
    if (force) renderAssetMemoryBadge(badge, null);
    return;
  }
  const applied = applyAssetSelects({
    clipEl: $("planClip"),
    clipTypeEl: $("planClipType"),
    vaeEl: $("planVae"),
    mem,
    force,
    emptyClip: "(select CLIP / text encoder)",
    emptyClipType: "(auto / default)",
    emptyVae: "(optional)",
  });
  renderAssetMemoryBadge(badge, applied ? mem : null);
}

function _syncDropdowns({ resetFields = false } = {}) {
  const safetensorsModels = (state.models || []).filter((m) =>
    String(m.path || m.name || "").toLowerCase().endsWith(".safetensors")
  );
  const selectedModel = state.qSelectedModel && String(state.qSelectedModel).toLowerCase().endsWith(".safetensors")
    ? state.qSelectedModel
    : "";
  const curModel = resetFields ? selectedModel : ($("planModel")?.value || selectedModel || "");
  fillModelSelect($("planModel"), safetensorsModels, curModel, {
    emptyLabel: "(select a BF16/FP16 .safetensors model)",
    allModels: state.models,
  });

  // Never inherit CLIP / CLIP type / VAE from `1 · Config` (which defaults to the first
  // alphabetical user preset); start empty on fresh open and only preserve values when
  // adjusting settings for the same model within the modal.
  const curClip = resetFields ? "" : ($("planClip")?.value || "");
  fillNamedFileSelect($("planClip"), state.clips || [], curClip, "(select CLIP / text encoder)");

  const clipTypes = (state.schema && state.schema.clip_types) || [];
  const curClipType = resetFields ? "" : ($("planClipType")?.value || "");
  fillNamedFileSelect($("planClipType"), clipTypes, curClipType, "(auto / default)");

  const curVae = resetFields ? "" : ($("planVae")?.value || "");
  fillNamedFileSelect($("planVae"), state.vaes || [], curVae, "(optional)");

  const promptSel = $("planPrompts");
  if (promptSel) {
    fillGroupedAssetSelect(promptSel, state.prompts || [], { preserveValue: !resetFields });
    if (resetFields) {
      _planPromptsAutoManaged = true;
      if ([...promptSel.options].some((o) => o.value === "default-64.txt")) {
        promptSel.value = "default-64.txt";
      }
    }
  }

  const hessSel = $("planHessian");
  if (hessSel) {
    const prevH = resetFields ? "" : (hessSel.value || "");
    const items = (_bundles || []).map((f) => ({ name: f.name, path: f.path }));
    fillNamedFileSelect(hessSel, items, prevH, "(none — Fisher RTN-only)");
  }

  const recipes = (state.schema && state.schema.clip_recipes) || "";
  if ($("planRecipeBox")) $("planRecipeBox").textContent = recipes;
  if ($("planClipRecipeTip")) $("planClipRecipeTip").title = recipes || "Common CLIP / VAE recipes";

  if (resetFields) {
    if ($("planProfile")) $("planProfile").value = "both";
    if ($("planAlgo")) $("planAlgo").value = "ldlq";
    if ($("planAlgoAuto")) $("planAlgoAuto").checked = _readPlanAlgoAutoPref();
    if ($("planMaxSlowdown")) $("planMaxSlowdown").value = "0.05";
    if ($("planRes")) $("planRes").value = "1024";
    _planRatios = ["1:1"];
    _planResMultiple = 64;
    if ($("planCfg")) $("planCfg").value = "1.0";
    if ($("planSteps")) $("planSteps").value = "8";
    _planMediaType = state.qMediaType === "video" ? "video" : "image";
    if ($("planFrames")) $("planFrames").value = _planMediaType === "video" ? String(DEFAULT_PLAN_VIDEO_FRAMES) : "";
    if ($("planAttn")) $("planAttn").value = "default";
    if ($("planTargetBpw")) $("planTargetBpw").value = "";
    if ($("planMaxVram")) $("planMaxVram").value = "";
    if ($("planNumPrompts")) $("planNumPrompts").value = "2";
    if ($("planProbeRes")) $("planProbeRes").value = "512";
    if ($("planProbeFrames")) $("planProbeFrames").value = "";
    if ($("planProbeSteps")) $("planProbeSteps").value = "4";
    if ($("planNegative")) $("planNegative").value = "";
    _applyRememberedPlanAssets(curModel, { force: true });
  } else if (!$("planClip")?.value) {
    _applyRememberedPlanAssets(curModel, { force: false });
  }
  _syncPlanMediaTypeUI();
  _syncAutoPlanPrompts();
  _renderPlanRatioChips();
}

function _syncPlanMediaTypeUI() {
  const isVideo = _planMediaType === "video";
  const imgBtn = $("planMediaImage");
  const vidBtn = $("planMediaVideo");
  if (imgBtn) {
    imgBtn.classList.toggle("active-toggle", !isVideo);
    imgBtn.setAttribute("aria-checked", String(!isVideo));
  }
  if (vidBtn) {
    vidBtn.classList.toggle("active-toggle", isVideo);
    vidBtn.classList.toggle("video-active", isVideo);
    vidBtn.setAttribute("aria-checked", String(isVideo));
  }
  $("planFramesWrap")?.classList.toggle("hidden", !isVideo);
  $("planProbeFramesWrap")?.classList.toggle("hidden", !isVideo);
  const sRow = $("planSampleRow");
  if (sRow) {
    sRow.classList.toggle("grid4", isVideo);
    sRow.classList.toggle("grid3", !isVideo);
  }
  const pRow = $("planProbeRow");
  if (pRow) {
    pRow.classList.toggle("grid4", isVideo);
    pRow.classList.toggle("grid3", !isVideo);
  }
}

function setPlanMediaType(type) {
  _planMediaType = type === "video" ? "video" : "image";
  if (_planMediaType === "video" && $("planFrames") && !$("planFrames").value.trim()) {
    $("planFrames").value = String(DEFAULT_PLAN_VIDEO_FRAMES);
  }
  _syncPlanMediaTypeUI();
  _syncAutoPlanPrompts();
  updatePlanUI();
}

function _syncAutoPlanPrompts() {
  if (!_planPromptsAutoManaged) return;
  const promptSel = $("planPrompts");
  if (!promptSel) return;
  const isVideo = _planMediaType === "video";
  const clipType = ($("planClipType")?.value || "").trim().toLowerCase();
  const candidates = isVideo
    ? (clipType === "minimax"
        ? ["minimax-h3-default-32.txt", "video-default-32.txt", "default-64.txt"]
        : ["video-default-32.txt", "default-64.txt"])
    : ["default-64.txt"];
  const optVals = new Set([...promptSel.options].map((o) => o.value));
  for (const cand of candidates) {
    if (optVals.has(cand)) {
      promptSel.value = cand;
      return;
    }
  }
}

function _renderPlanRatioChips() {
  renderRatioChipsControl($("planRatioChips"), $("planBucketPreview"), {
    ratios: _planRatios,
    resolution: $("planRes")?.value || "1024",
    multiple: _planResMultiple,
    multipleBox: $("planBucketMult"),
    onChange: (next) => {
      _planRatios = normalizeRatiosClient(next);
      _renderPlanRatioChips();
      updatePlanUI();
    },
    onMultipleChange: (nextMult) => {
      _planResMultiple = normalizeResolutionMultipleClient(nextMult);
      _renderPlanRatioChips();
      updatePlanUI();
    },
  });
}

export function refreshPlanBundles(data = null) {
  if (data && Array.isArray(data.files)) {
    _bundles = data.files;
    const hessSel = $("planHessian");
    if (hessSel) {
      const prevH = hessSel.value || "";
      fillNamedFileSelect(
        hessSel,
        _bundles.map((f) => ({ name: f.name, path: f.path })),
        prevH,
        "(none — Fisher RTN-only)"
      );
    }
  }
}

export function updatePlanUI() {
  const modal = $("autoPlanModal");
  if (!modal) return;
  const runBtn = $("planRunBtn");
  const pre = $("planPreflight");
  if (!runBtn || !pre) return;

  const errs = [];
  const warns = [];
  if (!(state.env && state.env.comfyui)) errs.push("ComfyUI path is not configured.");
  if (!$("planModel")?.value) errs.push("Select a source .safetensors diffusion model.");
  if (!$("planClip")?.value) errs.push("Select a CLIP / text encoder for forward/backward probing.");
  const msRaw = $("planMaxSlowdown")?.value.trim();
  const msVal = msRaw === "" ? 0.05 : Number(msRaw);
  if (!Number.isFinite(msVal) || msVal < 0) errs.push("Max slowdown must be >= 0 (e.g. 0.05 for +5%).");
  const resText = ($("planRes")?.value || "1024").trim();
  if (!parseResolutionInput(resText)) errs.push("Target resolution must be integer(s) >= 16 (e.g. 1024 or 1024, 1536).");
  const isVideo = _planMediaType === "video";
  const framesRaw = ($("planFrames")?.value || "").trim();
  const framesVal = framesRaw ? Number(framesRaw) : null;
  if (isVideo && framesRaw && (!Number.isInteger(framesVal) || framesVal < 2)) {
    errs.push("Frames must be blank (default: 120) or an integer >= 2.");
  }
  const effFrames = isVideo ? (framesVal && Number.isInteger(framesVal) && framesVal >= 2 ? framesVal : DEFAULT_PLAN_VIDEO_FRAMES) : null;
  if ($("planProbeFrames")) {
    $("planProbeFrames").placeholder = effFrames
      ? `default: ${Math.min(effFrames, 21)}`
      : "auto";
  }
  const pFramesRaw = ($("planProbeFrames")?.value || "").trim();
  const pFramesVal = pFramesRaw ? Number(pFramesRaw) : null;
  if (isVideo && pFramesRaw && (!Number.isInteger(pFramesVal) || pFramesVal < 2)) {
    errs.push("Probe frames must be blank (auto) or an integer >= 2.");
  }

  const isAlgoAuto = Boolean($("planAlgoAuto")?.checked);
  if ($("planAlgo")) $("planAlgo").disabled = isAlgoAuto;
  $("planAlgoAutoHint")?.classList.toggle("hidden", !isAlgoAuto);

  if (!isAlgoAuto && $("planAlgo")?.value === "rtn") {
    warns.push("RTN target: emits calibration-free YAML and benchmarks NVFP4 without calibrated input_scale.");
  }
  const ratiosTag = _planRatios.length === 1 && _planRatios[0] === "1:1" ? "" : ` (${_planRatios.join(",")})`;
  const framesTag = effFrames ? `, ${effFrames}f` : "";
  const autoTag = isAlgoAuto ? ", auto PTQ recipe" : "";
  const okTxt = `Ready (~10–35s single-GPU probe @ ${resText}px${ratiosTag}${framesTag}, max slowdown +${Math.round(Math.max(0, msVal) * 100)}%${autoTag})`;
  renderPreflight(pre, errs, warns, okTxt);

  const busy = Boolean(state.running);
  runBtn.disabled = busy || errs.length > 0;
  if ($("planCancelBtn")) $("planCancelBtn").disabled = !(state.running && state.runningKind === "plan");

  // Highlight matching quick-chip for max_slowdown
  document.querySelectorAll(".plan-ms-chip").forEach((chip) => {
    const cv = Number(chip.dataset.ms);
    chip.classList.toggle("active-toggle", Number.isFinite(msVal) && Math.abs(msVal - cv) < 1e-6);
  });
}

function _collectPayload() {
  const model = $("planModel").value;
  const isAlgoAuto = Boolean($("planAlgoAuto")?.checked);
  const payload = {
    model,
    profile: $("planProfile").value || "both",
    algorithm: isAlgoAuto ? "auto" : ($("planAlgo").value || "ldlq"),
    max_slowdown: Number($("planMaxSlowdown").value === "" ? 0.05 : $("planMaxSlowdown").value),
    clip: $("planClip").value || "",
    clip_type: $("planClipType").value || "",
    vae: $("planVae").value || "",
    resolution: $("planRes").value.trim() || "1024",
    aspect_ratios: normalizeRatiosClient(_planRatios).join(","),
    resolution_multiple: _planResMultiple,
    cfg: Number($("planCfg").value === "" ? 1.0 : $("planCfg").value),
    steps: Number($("planSteps").value === "" ? 8 : $("planSteps").value),
    sampler: "euler",
    scheduler: "simple",
    attention: $("planAttn").value || "default",
    prompts: $("planPrompts").value || "",
    num_prompts: Number($("planNumPrompts").value === "" ? 2 : $("planNumPrompts").value),
    probe_resolution: Number($("planProbeRes").value === "" ? 512 : $("planProbeRes").value),
    probe_steps: Number($("planProbeSteps").value === "" ? 4 : $("planProbeSteps").value),
    negative: $("planNegative").value || "",
  };
  if (_planMediaType === "video") {
    const frames = ($("planFrames")?.value || "").trim();
    payload.frames = frames !== "" ? Number(frames) : DEFAULT_PLAN_VIDEO_FRAMES;
    const pFrames = ($("planProbeFrames")?.value || "").trim();
    if (pFrames !== "") payload.probe_frames = Number(pFrames);
  }
  const bpw = $("planTargetBpw").value.trim();
  if (bpw !== "") payload.target_bpw = Number(bpw);
  const vram = $("planMaxVram").value.trim();
  if (vram !== "") payload.max_vram_gb = Number(vram);
  const hess = $("planHessian").value.trim();
  if (hess !== "") payload.hessian = hess;
  return payload;
}

function _fmtMap(obj) {
  const entries = Object.entries(obj || {});
  return entries.length ? entries.map(([k, v]) => `${k} ×${v}`).join(", ") : "none";
}

function _renderProfileCard(profKey, profObj, modelFile, { skippedSensitivity = false } = {}) {
  const s = profObj.summary || {};
  const pm = s.pred_gemm_ms || {};
  const hist = s.histogram || {};
  const total = Number(s.num_layers || 0) || Object.values(hist).reduce((a, b) => a + Number(b || 0), 0) || 1;
  const title = profKey === "quality" ? "Quality Profile (INT8 + BF16)" : "Speed Profile (4-bit + INT8 + BF16)";
  const badgeCls = profKey === "quality" ? "ok" : "violet";

  const keys = [
    ..._FMT_ORDER.filter((k) => Number(hist[k] || 0) > 0),
    ...Object.keys(hist).filter((k) => !_FMT_ORDER.includes(k) && Number(hist[k] || 0) > 0),
  ];
  const barSegs = keys
    .map((k) => {
      const cnt = Number(hist[k] || 0);
      const pct = (100 * cnt) / total;
      const col = _FMT_COLORS[k] || "var(--cyan)";
      const lbl = _FMT_LABELS[k] || k;
      return `<span class="ins-seg" style="width:${pct.toFixed(2)}%;background:${col}" title="${esc(lbl)}: ${cnt}/${total} (${pct.toFixed(1)}%)"></span>`;
    })
    .join("");
  const pills = keys
    .map((k) => {
      const cnt = Number(hist[k] || 0);
      const col = _FMT_COLORS[k] || "var(--cyan)";
      const lbl = _FMT_LABELS[k] || k;
      return `<span class="pill" style="border-color:${col};color:${col}">${esc(lbl)} ${cnt}</span>`;
    })
    .join("");

  const spBf16 = pm.speedup_vs_bf16 != null ? `${Number(pm.speedup_vs_bf16).toFixed(2)}× vs BF16` : "–";
  const rInt8 = pm.ratio_vs_int8 != null ? `${Number(pm.ratio_vs_int8).toFixed(2)}× INT8 time` : "";
  const slowPct = pm.slowdown_vs_peak_pct != null ? `+${Number(pm.slowdown_vs_peak_pct).toFixed(1)}% vs peak` : "";
  const savedName = state.plan.savedNames[profKey] || "";
  const yamlText = profObj.yaml || "";

  return `
    <div class="plan-card" data-prof="${esc(profKey)}">
      <div class="plan-card-head">
        <strong>${esc(title)}</strong>
        <span class="pill ${badgeCls}">${esc(profKey)}</span>
      </div>
      <div class="ins-bar">${barSegs}</div>
      <div class="pills compact">${pills}</div>
      <div class="plan-metrics-grid">
        <div class="plan-stat">
          <span class="k">Pred. GEMM</span>
          <span class="v">${pm.planned != null ? `${Number(pm.planned).toFixed(1)} ms/step` : "–"}</span>
          <span class="sub">${esc([spBf16, rInt8].filter(Boolean).join(" · "))}</span>
        </div>
        <div class="plan-stat">
          <span class="k">Est. Size</span>
          <span class="v">~${s.est_file_gib != null ? Number(s.est_file_gib).toFixed(2) : "–"} GiB</span>
          <span class="sub">${s.achieved_quant_bpw != null ? `${Number(s.achieved_quant_bpw).toFixed(2)} bpw` : ""}${slowPct ? ` · ${esc(slowPct)}` : ""}</span>
        </div>
      </div>
      <div class="plan-promo-lines">
        <div><span class="hint">Free-speed:</span> <span class="mono">${esc(_fmtMap(s.free_promoted))}</span></div>
        <div><span class="hint">Fisher upcast:</span> <span class="mono">${skippedSensitivity ? "skipped (0% slowdown)" : esc(_fmtMap(s.sensitivity_promoted))}</span></div>
        ${s.calibration_recipe && s.calibration_recipe.summary ? `<div title="${esc(s.calibration_recipe.reason || "")}"><span class="hint">Auto PTQ:</span> <span class="mono">${esc(s.calibration_recipe.summary)}</span></div>` : ""}
        ${s.low4_note ? `<div class="plan-note">${esc(s.low4_note)}</div>` : ""}
      </div>
      <details class="drawer plain plan-yaml-drawer">
        <summary>Preview generated YAML (${yamlText ? yamlText.split("\n").length : 0} lines)</summary>
        <div class="drawer-body"><pre class="modal-pre">${esc(yamlText)}</pre></div>
      </details>
      <div class="plan-card-actions">
        <button class="sm primary" type="button" data-plan-load="${esc(profKey)}" title="Load into Quantize Config Editor as an unsaved draft (${esc(_modelStem(modelFile))}-${esc(profKey)}.yaml)">Load into Editor →</button>
        <button class="sm" type="button" data-plan-save="${esc(profKey)}" title="Save directly to user/configs/">${savedName ? "Save Copy" : "Save to user/configs/"}</button>
        ${savedName ? `<span class="pill ok" data-plan-saved-pill="${esc(profKey)}">✓ ${esc(savedName)}</span>` : `<span class="pill ok hidden" data-plan-saved-pill="${esc(profKey)}"></span>`}
      </div>
    </div>
  `;
}

function _renderShapeTable(shapeTimings) {
  const entries = Object.entries(shapeTimings || {});
  if (!entries.length) return "";
  const fmtSet = new Set();
  for (const [, tmap] of entries) {
    for (const f of Object.keys(tmap || {})) fmtSet.add(f);
  }
  const fmts = [
    ..._FMT_ORDER.filter((f) => fmtSet.has(f)),
    ...[...fmtSet].filter((f) => !_FMT_ORDER.includes(f)),
  ];
  const thead = `<tr><th>Shape (M×K→N)</th>${fmts.map((f) => `<th>${esc(_FMT_LABELS[f] || f)}</th>`).join("")}</tr>`;
  const rows = entries
    .map(([sh, tmap]) => {
      const vals = fmts.map((f) => tmap[f]).filter((v) => v !== null && v !== undefined && Number.isFinite(Number(v)));
      const best = vals.length ? Math.min(...vals.map(Number)) : null;
      const cells = fmts
        .map((f) => {
          const v = tmap[f];
          if (v === null || v === undefined || !Number.isFinite(Number(v))) return `<td class="muted">n/a</td>`;
          const isBest = best !== null && Number(v) <= best + 1e-3;
          return `<td class="${isBest ? "plan-best-ms" : ""}">${Number(v).toFixed(3)} ms</td>`;
        })
        .join("");
      return `<tr><td class="mono">${esc(sh)}</td>${cells}</tr>`;
    })
    .join("");
  return `
    <details class="drawer plain mt-sm">
      <summary>Target-GPU per-shape latencies (${entries.length} unique shapes)</summary>
      <div class="drawer-body">
        <div class="plan-table-wrap">
          <table class="plan-shape-table"><thead>${thead}</thead><tbody>${rows}</tbody></table>
        </div>
      </div>
    </details>
  `;
}

export function renderPlanResult(data) {
  state.plan.data = data;
  state.plan.savedNames = {};

  const banner = $("planResBanner");
  const cardsEl = $("planResCards");
  const shapesEl = $("planResShapes");
  if (!banner || !cardsEl || !shapesEl) return;

  const profs = data.profiles || {};
  const profKeys = ["quality", "speed"].filter((k) => profs[k]);
  const nvBadge = data.nvfp4_fast_matmul
    ? `<span class="pill violet">nvfp4 fast_matmul</span>`
    : `<span class="pill warn">nvfp4_fast_matmul=off</span>`;
  const ckptBadge = data.used_checkpointing ? `<span class="pill cyan">grad-ckpt</span>` : "";
  const fastBadge = data.skipped_sensitivity
    ? `<span class="pill cyan" title="max_slowdown=0 (no BPW/VRAM cap): skipped probe trajectory, Fisher backward, and weight scoring">fast-path (0% slowdown)</span>`
    : "";
  const peakBadge = data.peak_vram_gib != null
    ? `<span class="pill">peak ${esc(`${data.peak_vram_gib} GiB`)}</span>`
    : "";

  banner.innerHTML = `
    <div class="flex-row row-between row-wrap">
      <div class="flex-row row-wrap">
        <strong>${esc(data.gpu || "GPU")}</strong>
        ${nvBadge}
        ${ckptBadge}
        ${fastBadge}
        <span class="pill">${esc(data.elapsed_seconds != null ? `${data.elapsed_seconds}s` : "")}</span>
        ${peakBadge}
        <span class="hint mono">${esc(data.model || "")} · res=${esc((data.resolutions || []).join(","))} · cfg=${esc(data.cfg)} · steps=${esc(data.steps)} · ${esc(data.algorithm)}</span>
      </div>
      ${profKeys.length > 1 ? `<button class="xs" id="planSaveBothBtn" type="button" title="Save both Quality and Speed YAMLs to user/configs/">Save Both</button>` : ""}
    </div>
  `;

  cardsEl.innerHTML = profKeys
    .map((k) => _renderProfileCard(k, profs[k], data.model, { skippedSensitivity: Boolean(data.skipped_sensitivity) }))
    .join("");
  shapesEl.innerHTML = _renderShapeTable(data.shape_timings_ms);

  cardsEl.querySelectorAll("[data-plan-load]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const pk = btn.dataset.planLoad;
      const yamlText = profs[pk] && profs[pk].yaml;
      if (!yamlText) return;
      const stem = `${_modelStem(data.model)}-${pk}`;
      closeAutoPlanModal();
      await hooks.openConfigInQuantize(yamlText, stem, {
        draftLabel: `auto-planned ${pk}`,
        selectModelPath: state.plan.modelPath || "",
      });
    });
  });

  const saveOne = async (pk, btnEl = null) => {
    const yamlText = profs[pk] && profs[pk].yaml;
    if (!yamlText) return null;
    const fname = _uniqueUserConfigName(`${_modelStem(data.model)}-${pk}`);
    if (btnEl) btnEl.disabled = true;
    try {
      const res = await api.saveConfig(fname, yamlText);
      const saved = (res && res.name) || `user/${fname}`;
      state.plan.savedNames[pk] = saved;
      state.configs = await api.listFiles("config");
      hooks.renderConfigSelect({ preserveValue: true });
      const pill = cardsEl.querySelector(`[data-plan-saved-pill="${pk}"]`);
      if (pill) {
        pill.textContent = `✓ ${saved}`;
        pill.classList.remove("hidden");
      }
      if (btnEl) btnEl.textContent = "Save Copy";
      return saved;
    } catch (err) {
      showErrorModal({ title: "Save planned config failed", errors: [err.message] });
      return null;
    } finally {
      if (btnEl) btnEl.disabled = false;
    }
  };

  cardsEl.querySelectorAll("[data-plan-save]").forEach((btn) => {
    btn.addEventListener("click", () => saveOne(btn.dataset.planSave, btn));
  });

  const saveBothBtn = $("planSaveBothBtn");
  if (saveBothBtn) {
    saveBothBtn.addEventListener("click", async () => {
      saveBothBtn.disabled = true;
      const saved = [];
      for (const pk of profKeys) {
        const s = await saveOne(pk, cardsEl.querySelector(`[data-plan-save="${pk}"]`));
        if (s) saved.push(s);
      }
      saveBothBtn.textContent = saved.length === profKeys.length ? `✓ Saved ${saved.length} configs` : "Save Both";
      saveBothBtn.disabled = false;
    });
  }

  _setModalMode("result");
}

export async function onPlanJobDone({ ok, resultId, modelPath, cancelled } = {}) {
  if (ok && resultId) {
    state.plan.resultId = resultId;
    if (modelPath) state.plan.modelPath = modelPath;
    try {
      const data = await api.getPlanResult(resultId);
      renderPlanResult(data);
    } catch (err) {
      showErrorModal({ title: "Could not load Auto-Plan result", errors: [err.message] });
      _setModalMode("config");
    }
  } else if (cancelled) {
    _setModalMode("config");
  }
}

export function openAutoPlanModal({ reopenRunning = false } = {}) {
  const modal = $("autoPlanModal");
  if (!modal) return;
  modal.classList.add("open");

  if (reopenRunning || (state.running && state.runningKind === "plan")) {
    _setModalMode("running");
    return;
  }
  const selectedModel = state.qSelectedModel && String(state.qSelectedModel).toLowerCase().endsWith(".safetensors")
    ? state.qSelectedModel
    : "";
  const sameRun = Boolean(state.plan.data && state.plan.modelPath && state.plan.modelPath === selectedModel);
  const needReset = !sameRun && (_lastConfiguredModel === null || _lastConfiguredModel !== selectedModel);
  _syncDropdowns({ resetFields: needReset });
  _lastConfiguredModel = $("planModel")?.value || selectedModel;
  if (!_bundles.length) {
    api.listHessians().then((d) => refreshPlanBundles(d)).catch(() => {});
  }
  if (sameRun && _viewMode === "result") {
    _setModalMode("result");
  } else {
    _setModalMode("config");
  }
}

export function closeAutoPlanModal() {
  $("autoPlanModal")?.classList.remove("open");
}

export function initPlanModal() {
  $("openAutoPlanBtn")?.addEventListener("click", () => {
    openAutoPlanModal({ reopenRunning: Boolean(state.running && state.runningKind === "plan") });
  });
  $("planCloseX")?.addEventListener("click", closeAutoPlanModal);
  $("planCloseBtn")?.addEventListener("click", closeAutoPlanModal);
  bindBackdropClose($("autoPlanModal"), closeAutoPlanModal);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && $("autoPlanModal")?.classList.contains("open")) {
      closeAutoPlanModal();
    }
  });

  $("planClipRecipeTip")?.addEventListener("click", () => {
    $("planRecipeBox")?.classList.toggle("hidden");
  });

  $("planModel")?.addEventListener("change", () => {
    _lastConfiguredModel = $("planModel")?.value || "";
    _applyRememberedPlanAssets(_lastConfiguredModel, { force: true });
    updatePlanUI();
  });
  $("planClip")?.addEventListener("change", () => {
    $("planAssetMemBadge")?.classList.add("hidden");
    if (!$("planClip").value.trim() && $("planClipType")) $("planClipType").value = "";
    updatePlanUI();
  });
  $("planMediaImage")?.addEventListener("click", () => setPlanMediaType("image"));
  $("planMediaVideo")?.addEventListener("click", () => setPlanMediaType("video"));
  $("planClipType")?.addEventListener("change", () => {
    $("planAssetMemBadge")?.classList.add("hidden");
    _syncAutoPlanPrompts();
  });
  $("planPrompts")?.addEventListener("change", () => {
    _planPromptsAutoManaged = false;
  });
  $("planVae")?.addEventListener("change", () => $("planAssetMemBadge")?.classList.add("hidden"));
  $("planRes")?.addEventListener("input", () => {
    _renderPlanRatioChips();
    updatePlanUI();
  });
  $("planAlgoAuto")?.addEventListener("change", () => {
    _savePlanAlgoAutoPref(Boolean($("planAlgoAuto").checked));
    updatePlanUI();
  });
  for (const id of [
    "planProfile", "planAlgo", "planMaxSlowdown", "planClipType", "planVae",
    "planCfg", "planSteps", "planFrames", "planProbeFrames", "planAttn",
  ]) {
    $(id)?.addEventListener("input", updatePlanUI);
    $(id)?.addEventListener("change", updatePlanUI);
  }

  document.querySelectorAll(".plan-ms-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const inp = $("planMaxSlowdown");
      if (inp) inp.value = chip.dataset.ms;
      updatePlanUI();
    });
  });

  $("planBackBtn")?.addEventListener("click", () => {
    _syncDropdowns({ resetFields: false });
    _setModalMode("config");
  });

  $("planCancelBtn")?.addEventListener("click", () => handleCancel());

  $("planRunBtn")?.addEventListener("click", async () => {
    if (state.running) return;
    const payload = _collectPayload();
    _lastConfiguredModel = payload.model;
    state.plan.modelPath = payload.model;
    state.plan.data = null;
    state.plan.resultId = null;
    _setModalMode("running");
    await runPlanJob(payload);
  });
}
