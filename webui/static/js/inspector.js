/**
 * Model Compare (Checkpoint Layer Inspector) view.
 *
 * Phase 1 (instant, zero-torch): compares per-layer quantization metadata
 * across an optional reference + 1..N checkpoints, rendered as a
 * prefix-grouped collapsible tree with one aligned column per model.
 * Phase 2 weight-analysis metrics (`state.inspector.metrics`) are overlaid
 * onto the same rows / summary cards when present.
 */
import { api } from "../api.js";
import { $, copyTextToClipboard, esc, fillModelSelect, fmtBytes, fmtCompactNum, hooks, state } from "./state.js";
import { openMarkdownFallbackModal } from "./modals.js";
import {
  buildNodeTintStyle, buildPrefixTree, expandPathAncestors, findFirstLeafInTree,
  naturalCompare, policyColor,
} from "./layers.js";
import { handleCancel, runWeightCompareJob } from "./jobs.js";

const _openPaths = new Set();
let _seededKey = "";
let _refreshTimer = null;
let _seq = 0;
let _inspectPromise = null;
let _inspectAbort = null;

const SHORT_FORMAT = {
  int8_tensorwise: "int8",
  float8_e4m3fn: "fp8_e4m3",
  float8_e5m2: "fp8_e5m2",
  asym_w4a8_int8: "w4a8",
  convrot_w4a4: "w4a4",
  w3a8_int8: "w3a8",
  w5a8_int8: "w5a8",
  w6a8_int8: "w6a8",
  fp8_legacy: "fp8_legacy",
  int8_legacy: "int8_legacy",
  tensor: "tensor",
};

function _shortFmt(fmt) {
  return SHORT_FORMAT[fmt] || fmt || "?";
}

function formatColor(fmt) {
  if (fmt === "fp8_legacy") return "var(--lt-fp8-e4m3)";
  if (fmt === "int8_legacy") return "var(--lt-int8)";
  if (fmt === "fitq") return "var(--lt-w4a4)";
  if (fmt && fmt.startsWith("gguf_")) {
    if (fmt.startsWith("gguf_q8")) return "var(--lt-int8)";
    if (fmt.startsWith("gguf_q5") || fmt.startsWith("gguf_q6")) return "var(--lt-w5a8)";
    if (fmt.startsWith("gguf_q4") || fmt.startsWith("gguf_iq4")) return "var(--lt-w4a8)";
    return "var(--lt-w3a8)";
  }
  if (fmt === "tensor") return "var(--lt-excluded)";
  if (fmt === "unknown" || fmt === "absent") return "var(--lt-error)";
  const low = String(fmt || "").toLowerCase();
  if (low.endsWith("_nvfp4") || low.endsWith("_fp4")) return "var(--lt-nvfp4)";
  if (low.endsWith("_fp8")) return "var(--lt-fp8-e4m3)";
  if (low.endsWith("_int8")) return "var(--lt-int8)";
  if (low.endsWith("_int4")) return "var(--lt-w4a4)";
  if (low.endsWith("_sealed") || low.endsWith("_opaque")) return "var(--lt-excluded)";
  return policyColor(fmt);
}

const _num = (v) => fmtCompactNum(v, 4);

function _statLine(st) {
  if (!st) return "–";
  const bits = [];
  if (st.value !== undefined) bits.push(`value ${_num(st.value)}`);
  if (st.min !== undefined) bits.push(`min ${_num(st.min)}`);
  if (st.median !== undefined) bits.push(`med ${_num(st.median)}`);
  if (st.max !== undefined) bits.push(`max ${_num(st.max)}`);
  bits.push(`n=${st.numel}`);
  if (st.nan_count) bits.push(`nan ${st.nan_count}`);
  if (st.inf_count) bits.push(`inf ${st.inf_count}`);
  if (st.zero_count) bits.push(`zero ${st.zero_count}`);
  if (st.partial) bits.push(`sampled ${st.sampled}`);
  return bits.join(" · ");
}

// ---------------------------------------------------------------------------
// Phase 2 metrics (null until a weight-analysis job has been merged in)
// ---------------------------------------------------------------------------
function metricForLayer(layerName, modelIndex) {
  const met = state.inspector.metrics;
  if (!met || !met.byLayer) return null;
  const arr = met.byLayer instanceof Map ? met.byLayer.get(layerName) : met.byLayer[layerName];
  return arr ? arr[modelIndex] || null : null;
}

function _metricBadge(met) {
  if (!met) return "";
  if (met.dequant_error) return `<span class="ins-metric err" title="${esc(met.dequant_error)}">!</span>`;
  if (met.exact) return `<span class="ins-metric ok" title="exact match (kept)">exact</span>`;
  if (met.sqnr_db !== undefined && met.sqnr_db !== null) {
    const q = Number(met.sqnr_db);
    const cls = q >= 35 ? "ok" : q >= 25 ? "warn" : "err";
    return `<span class="ins-metric ${cls}" title="SQNR ${q.toFixed(2)} dB">${q.toFixed(1)} dB</span>`;
  }
  return "";
}

function _detailMetrics(met) {
  const bits = [];
  if (met.dequant_error) bits.push(`<div class="ins-kv"><span>dequant</span><span class="text-err">${esc(met.dequant_error)}</span></div>`);
  if (met.exact) bits.push(`<div class="ins-kv"><span>exact</span><span>✓ identical</span></div>`);
  if (met.sqnr_db !== undefined && met.sqnr_db !== null) bits.push(`<div class="ins-kv"><span>SQNR</span><span>${esc(Number(met.sqnr_db).toFixed(2))} dB</span></div>`);
  if (met.rel_l2 !== undefined && met.rel_l2 !== null) bits.push(`<div class="ins-kv"><span>Rel L2</span><span>${esc(Number(met.rel_l2).toPrecision(3))}</span></div>`);
  if (met.max_abs !== undefined && met.max_abs !== null) bits.push(`<div class="ins-kv"><span>Max Abs</span><span>${esc(Number(met.max_abs).toPrecision(3))}</span></div>`);
  if (met.cos_sim !== undefined && met.cos_sim !== null) bits.push(`<div class="ins-kv"><span>Cosine</span><span>${esc(Number(met.cos_sim).toFixed(5))}</span></div>`);
  if (met.nmse !== undefined && met.nmse !== null) bits.push(`<div class="ins-kv"><span>H-NMSE</span><span>${esc(Number(met.nmse).toPrecision(3))}</span></div>`);
  return bits.length ? `<div class="ins-det-sub">weight analysis</div>${bits.join("")}` : "";
}

// ---------------------------------------------------------------------------
// Phase 2: deep weight analysis (compare-weights job + metrics overlay)
// ---------------------------------------------------------------------------
async function loadInspectorBundles() {
  const sel = $("insBundle");
  if (!sel) return;
  const prev = sel.value || "";
  sel.innerHTML = "";
  const none = document.createElement("option");
  none.value = "";
  none.textContent = "(None — weight-space SQNR / L2 / Cosine only)";
  sel.appendChild(none);
  try {
    const data = await api.listHessians();
    for (const f of (data && data.files) || []) {
      if (f.is_awq) continue;
      const o = document.createElement("option");
      o.value = f.name;
      const bits = [f.n_prompts ? `${f.n_prompts}p` : null, f.model || null, f.is_cumulative ? "cumulative" : null].filter(Boolean);
      o.textContent = bits.length ? `${f.name} (${bits.join(" · ")})` : f.name;
      o.title = `${f.name} · ${fmtBytes(f.size_bytes || 0)}`;
      sel.appendChild(o);
    }
  } catch (_) {}
  if (prev && [...sel.options].some((o) => o.value === prev)) sel.value = prev;
}

function _selectionKey() {
  const ins = state.inspector;
  return JSON.stringify([ins.ref, ins.candidates, Boolean(ins.allTensors)]);
}

let _insDetectSeq = 0;

function _insLoaderMode() {
  const el = $("insLoaderMode");
  return (el && el.value) || "auto";
}

function renderInspectorDetectedLoaders() {
  const box = $("insLoaderDetected");
  const useBtn = $("insUseDetectedLoaders");
  const wrap = $("insLoaderCustomWrap");
  if (!box || !wrap) return;
  const mode = _insLoaderMode();
  wrap.classList.toggle("hidden", mode !== "custom");

  const det = state.inspector.detectedLoaders;
  const customItems = (det && Array.isArray(det.items))
    ? det.items.filter((it) => it.detected)
    : [];
  const copyable = customItems.filter((it) => it.scoped_spec);
  if (useBtn) useBtn.classList.toggle("hidden", mode !== "custom" || !copyable.length);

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

async function refreshInspectorLoaderDetection() {
  const ins = state.inspector;
  const paths = [...ins.candidates].filter(Boolean);
  const seq = ++_insDetectSeq;
  if (!paths.length) {
    ins.detectedLoaders = null;
    renderInspectorDetectedLoaders();
    updateWeightHint();
    return;
  }
  try {
    const res = await api.detectLoaders(paths);
    if (seq !== _insDetectSeq) return;
    ins.detectedLoaders = res && res.ok ? res : null;
  } catch (_) {
    if (seq !== _insDetectSeq) return;
    ins.detectedLoaders = null;
  }
  renderInspectorDetectedLoaders();
  updateWeightHint();
}

function _refIsGguf() {
  return String(state.inspector.ref || "").toLowerCase().endsWith(".gguf");
}

function _hasGgufCandidate() {
  return (state.inspector.candidates || []).some((p) => String(p || "").toLowerCase().endsWith(".gguf"));
}

function _canRunWeights() {
  const ins = state.inspector;
  if (!ins.ref || !ins.candidates.length || !ins.result) return false;
  if (_refIsGguf()) return false;
  const mode = _insLoaderMode();
  if (mode === "native" && _hasGgufCandidate()) return false;
  if (mode === "custom" && _hasGgufCandidate() && !($("insLoaders")?.value || "").trim()) return false;
  return true;
}

function updateWeightHint() {
  const ins = state.inspector;
  const hint = $("insWeightHint");
  const btn = $("insRunWeights");
  if (!hint || !btn) return;
  const mode = _insLoaderMode();
  let msg = "";
  if (!ins.ref) msg = "Requires a reference model — pick one in Card 1 (optional for Phase 1 inspection, required here).";
  else if (_refIsGguf()) msg = "Reference model (--orig) must be a .safetensors checkpoint.";
  else if (!ins.candidates.length) msg = "Select at least one candidate checkpoint in Card 1.";
  else if (mode === "native" && _hasGgufCandidate()) msg = "GGUF checkpoints require Model Loader set to Auto or Custom (not Native only).";
  else if (mode === "custom" && _hasGgufCandidate() && !($("insLoaders")?.value || "").trim()) msg = "Enter a custom --loader spec for GGUF checkpoints or switch Model Loader to Auto.";
  else if (ins.result && (ins.result.models || []).some((m) => m && !m.is_ref && m.weight_compare_supported === false)) {
    msg = "Some selected external checkpoints do not expose per-layer weights and will be skipped automatically; remaining models will be scored normally.";
  }
  hint.textContent = msg || "Compares each candidate's dequantized weights against the reference: SQNR, Rel L2, Max Abs, Cosine (+ Hessian NMSE with a bundle).";
  btn.disabled = !_canRunWeights() || Boolean(state.running || state.refreshingModels);
}

export async function loadWeightMetrics() {
  const ins = state.inspector;
  if (!ins.resultId) return;
  const res = await ensureInspectorResult();
  if (!res || !res.models) return;
  let data;
  try {
    data = await api.weightCompareResult(ins.resultId);
  } catch (err) {
    const pill = $("insPhasePill");
    if (pill) {
      pill.textContent = "result error";
      pill.className = "pill err";
      pill.title = err.message;
    }
    return;
  }
  const models = res.models;
  const byPath = new Map();
  models.forEach((m, i) => byPath.set(m.path, i));
  const byLayer = new Map();
  const byModel = new Array(models.length).fill(null);
  for (const [ckpt, summary] of Object.entries(data || {})) {
    if (ckpt === "orig" || ckpt === "bundle" || !summary || typeof summary !== "object") continue;
    let idx = byPath.get(ckpt);
    if (idx === undefined) {
      const base = String(ckpt).split(/[\\/]/).pop();
      idx = models.findIndex((m) => m && !m.is_ref && m.name === base);
    }
    if (idx === undefined || idx < 0) continue;
    byModel[idx] = {
      mean_sqnr_db: summary.mean_sqnr_db, min_sqnr_db: summary.min_sqnr_db,
      mean_rel_l2: summary.mean_rel_l2, mean_cos_sim: summary.mean_cos_sim,
      mean_nmse: summary.mean_nmse, mean_w_err: summary.mean_w_err,
      scored: summary.scored, kept: summary.kept, layers: summary.layers,
      unsupported_reason: summary.unsupported_reason || null,
      loader: summary.loader || null,
    };
    for (const row of summary.per_layer || []) {
      if (!row || !row.layer) continue;
      if (!byLayer.has(row.layer)) byLayer.set(row.layer, new Array(models.length).fill(null));
      byLayer.get(row.layer)[idx] = row;
    }
  }
  ins.metrics = { byLayer, byModel, bundle: data ? data.bundle : null };
  ins._metricsKey = _selectionKey();
  const hasNmse = Boolean(data && data.bundle)
    || [...byLayer.values()].some((arr) => (arr || []).some((m) => m && m.nmse !== null && m.nmse !== undefined));
  const sort = $("insSort");
  if (sort) {
    for (const opt of sort.options) {
      if (opt.value === "tree") continue;
      opt.disabled = opt.value === "h_nmse" ? !hasNmse : false;
    }
    if (sort.value === "h_nmse" && !hasNmse) sort.value = "tree";
  }
  renderInspectorSummary();
  renderInspectorTree();
  if (ins.selected) openDetail(ins.selected);
}

// ---------------------------------------------------------------------------
// Model selection (reference select + candidate chips / pick-list)
// ---------------------------------------------------------------------------
export function renderInspectorModels() {
  const ins = state.inspector;
  const sel = $("insRef");
  if (!sel) return;
  const models = state.models || [];
  const q = ($("insModelFilter").value || "").trim().toLowerCase();
  const list = q ? models.filter((m) => m.name.toLowerCase().includes(q)) : models;
  const want = ins.ref || sel.value || "";
  fillModelSelect(sel, list, want, {
    emptyLabel: "(None — compare models directly)",
    allModels: models,
  });
  ins.ref = sel.value || "";
  if (models.length) {
    ins.candidates = ins.candidates.filter((p) => p !== ins.ref && models.some((m) => m.path === p));
  }

  const chips = $("insCandChips");
  if (chips) {
    chips.innerHTML = ins.candidates.length
      ? ins.candidates.map((path, idx) => {
        const m = models.find((it) => it.path === path);
        const label = m ? m.name : path.split("/").pop();
        return `<span class="chip" title="${esc(path)}"><strong>#${idx + 1}</strong> ` +
          `<span class="chip-name">${esc(label)}</span>` +
          `<span class="chip-x" data-ins-remove="${esc(path)}">×</span></span>`;
      }).join("")
      : `<span class="muted-sm">No checkpoints selected — click models below</span>`;
    chips.querySelectorAll("[data-ins-remove]").forEach((x) => {
      x.addEventListener("click", () => {
        ins.candidates = ins.candidates.filter((p) => p !== x.dataset.insRemove);
        renderInspectorModels();
        refreshInspector();
      });
    });
  }
  const cnt = $("insCandCount");
  if (cnt) cnt.textContent = `${ins.candidates.length} selected`;

  const box = $("insCandList");
  if (box) {
    if (!list.length) {
      box.innerHTML = `<div class="empty-note">${models.length ? "No models match filter." : "No models found."}</div>`;
    } else {
      const selSet = new Set(ins.candidates);
      box.innerHTML = list.map((m) => {
        const isRef = m.path === ins.ref;
        const picked = selSet.has(m.path);
        const idx = ins.candidates.indexOf(m.path);
        const mark = isRef ? "ref" : (picked ? `✓ #${idx + 1}` : "+");
        return `<div class="pick-item${picked ? " selected" : ""}${isRef ? " disabled" : ""}" ` +
          `data-path="${esc(m.path)}" title="${esc(m.path)}">` +
          `<span class="pick-name">${esc(m.name)}</span><span class="pick-mark">${mark}</span></div>`;
      }).join("");
      box.querySelectorAll(".pick-item").forEach((el) => {
        el.addEventListener("click", () => {
          const p = el.dataset.path;
          if (p === ins.ref) return;
          if (ins.candidates.includes(p)) ins.candidates = ins.candidates.filter((x) => x !== p);
          else ins.candidates = [...ins.candidates, p];
          renderInspectorModels();
          refreshInspector();
        });
      });
    }
  }
}

export function refreshInspector() {
  refreshInspectorLoaderDetection();
  clearTimeout(_refreshTimer);
  _refreshTimer = setTimeout(() => { _inspectPromise = _runInspect(); }, 220);
}

/**
 * Resolve with the Phase 1 inspection result, running one now if it is missing
 * (e.g. after a page reload that reconnected to a running weight-compare job).
 */
export async function ensureInspectorResult() {
  const ins = state.inspector;
  if (ins.result && ins.result.models) return ins.result;
  clearTimeout(_refreshTimer);
  _inspectPromise = _runInspect();
  await _inspectPromise;
  return ins.result;
}

async function _runInspect() {
  const ins = state.inspector;
  const ref = ins.ref || "";
  const models = [...ins.candidates];
  const box = $("insTree");
  const bar = $("insInspectBar");
  if (_inspectAbort) {
    _inspectAbort.abort();
    _inspectAbort = null;
  }
  if (!ref && !models.length) {
    ins.result = null;
    ins.selected = null;
    $("insSummary").innerHTML = "";
    $("insDetailCard").classList.add("hidden");
    $("insLayerPill").textContent = "0 layers";
    $("insLegend").innerHTML = "";
    if (bar) bar.classList.add("hidden");
    $("insSummary").classList.remove("loading-soft");
    if (box) {
      box.classList.remove("loading-soft");
      box.innerHTML = `<div class="empty-note">Select one or more checkpoints on the left to inspect.</div>`;
    }
    updateWeightHint();
    return;
  }
  const seq = ++_seq;
  const ac = typeof AbortController !== "undefined" ? new AbortController() : null;
  _inspectAbort = ac;
  $("insLayerPill").textContent = "inspecting…";
  if (bar) bar.classList.remove("hidden");
  $("insSummary").classList.add("loading-soft");
  if (box) box.classList.add("loading-soft");
  try {
    const res = await api.inspectModels(
      { ref: ref || null, models, all_tensors: Boolean(ins.allTensors) },
      ac ? { signal: ac.signal } : {},
    );
    if (seq !== _seq) return;
    ins.result = res;
    if (ins._metricsKey !== _selectionKey()) {
      ins.metrics = null;
      ins._metricsKey = null;
      const sort = $("insSort");
      if (sort) {
        sort.value = "tree";
        for (const opt of sort.options) if (opt.value !== "tree") opt.disabled = true;
      }
    }
    renderInspectorSummary();
    renderInspectorTree();
    if (ins.selected && res.layers && res.layers.some((L) => L.name === ins.selected)) openDetail(ins.selected);
    else $("insDetailCard").classList.add("hidden");
    updateWeightHint();
  } catch (err) {
    if (err && err.name === "AbortError") return;
    if (seq !== _seq) return;
    ins.result = null;
    $("insSummary").innerHTML = "";
    $("insLayerPill").textContent = "error";
    $("insLegend").innerHTML = "";
    if (box) box.innerHTML = `<div class="empty-note text-err">${esc(err.message)}</div>`;
    updateWeightHint();
  } finally {
    if (seq === _seq) {
      if (_inspectAbort === ac) _inspectAbort = null;
      if (bar) bar.classList.add("hidden");
      $("insSummary").classList.remove("loading-soft");
      if (box) box.classList.remove("loading-soft");
    }
  }
}

// ---------------------------------------------------------------------------
// Summary strip (one compact card per model)
// ---------------------------------------------------------------------------
export function renderInspectorSummary() {
  const box = $("insSummary");
  const res = state.inspector.result;
  if (!box) return;
  if (!res || !res.models || !res.models.length) {
    box.innerHTML = "";
    return;
  }
  box.innerHTML = res.models.map((m, idx) => _summaryCard(m, idx, res)).join("");
}

function _modelTag(m, idx, models) {
  if (m && m.is_ref) return "Ref";
  const before = (models || []).slice(0, idx).filter((x) => x && !x.is_ref).length;
  return `#${before + 1}`;
}

function _headerRow(models) {
  const cells = (models || []).map((m, i) =>
    `<span class="ins-cell ins-hcell" title="${esc(m.name)}">` +
    `<span class="ins-hname">${esc(_modelTag(m, i, models))}</span>` +
    `<span class="ins-hfile">${esc(m.name)}</span></span>`
  ).join("");
  return `<div class="lt-row ins-row ins-header" style="padding-left:6px;--ins-n:${(models || []).length}">` +
    `<span class="ins-namecell"><span class="lt-name">Layer</span></span>` +
    `<span class="lt-shape ins-shape">Shape</span>${cells}</div>`;
}

function _summaryCard(m, idx, res) {
  const counts = Object.entries(m.format_counts || {});
  const segs = counts.map(([fmt, c]) =>
    `<span class="ins-seg" style="width:${Number(c.pct || 0).toFixed(2)}%;background:${formatColor(fmt)}" ` +
    `title="${esc(fmt)}: ${c.layers} layers · ${Number(c.pct || 0).toFixed(1)}% of params"></span>`
  ).join("");
  const legend = counts.map(([fmt, c]) =>
    `<span class="lt-leg-chip" title="${esc(fmt)}: ${c.layers} layers, ${c.params} params">` +
    `<span class="lt-dot" style="background:${formatColor(fmt)}"></span>${esc(_shortFmt(fmt))} ${c.layers}</span>`
  ).join("");

  const actCounts = {};
  for (const L of res.layers || []) {
    const e = L.per_model[idx];
    if (e && e.present !== false) actCounts[e.act_quant || "?"] = (actCounts[e.act_quant || "?"] || 0) + 1;
  }
  const actBits = [];
  if (actCounts.static) actBits.push(`<span class="pill cyan" title="static scalar activation scaling (input_scale)">static ×${actCounts.static}</span>`);
  if (actCounts["per-channel"]) actBits.push(`<span class="pill cyan" title="per-channel input scale vector">ch-scale ×${actCounts["per-channel"]}</span>`);
  if (actCounts.dynamic) actBits.push(`<span class="pill violet" title="runtime dynamic activation scaling">dynamic ×${actCounts.dynamic}</span>`);

  let provPill = "";
  const prov = m.ditquant_meta;
  if (prov) {
    const settings = prov.settings || {};
    const bits = [prov.version ? `v${prov.version}` : "", settings.algorithm || "", settings.scale || ""].filter(Boolean);
    if (bits.length) {
      provPill = `<span class="pill" title="${esc(JSON.stringify(prov).slice(0, 400))}">ditquant ${esc(bits.join(" · "))}</span>`;
    }
  }
  const ggufArch = m.gguf_meta && m.gguf_meta["general.architecture"]
    ? `<span class="pill" title="GGUF architecture metadata">gguf: ${esc(m.gguf_meta["general.architecture"])}</span>`
    : "";

  const met = state.inspector.metrics && state.inspector.metrics.byModel ? state.inspector.metrics.byModel[idx] : null;
  const metBits = [];
  if (met) {
    if (met.unsupported_reason) {
      metBits.push(`<span class="pill warn" title="${esc(met.unsupported_reason)}">weight analysis skipped</span>`);
    } else {
      if (met.mean_sqnr_db !== undefined && met.mean_sqnr_db !== null) metBits.push(`<span class="pill ok" title="mean SQNR">mean SQNR ${esc(Number(met.mean_sqnr_db).toFixed(2))} dB</span>`);
      if (met.min_sqnr_db !== undefined && met.min_sqnr_db !== null) metBits.push(`<span class="pill warn" title="worst layer SQNR">min SQNR ${esc(Number(met.min_sqnr_db).toFixed(2))} dB</span>`);
      if (met.mean_rel_l2 !== undefined && met.mean_rel_l2 !== null) metBits.push(`<span class="pill">mean Rel L2 ${esc(Number(met.mean_rel_l2).toPrecision(3))}</span>`);
      if (met.mean_nmse !== undefined && met.mean_nmse !== null) metBits.push(`<span class="pill">mean H-NMSE ${esc(Number(met.mean_nmse).toPrecision(3))}</span>`);
    }
    if (met.loader) metBits.push(`<span class="pill" title="Custom loader used for weight analysis">${esc(met.loader)}</span>`);
  }

  const prefPill = m.stripped_prefix
    ? `<span class="pill cyan" title="Wrapper prefix stripped to align layers across checkpoints">prefix: ${esc(m.stripped_prefix)}</span>`
    : "";

  const canPatch = Boolean(
    m.path && m.patchable !== false && !String(m.name || "").toLowerCase().endsWith(".gguf")
  );
  const patchBtn = canPatch
    ? `<button class="xs" type="button" data-ins-patch="${esc(m.path)}" title="Open in Model Patch (zero-requant edits)">Model Patch →</button>`
    : "";

  const noteLines = [];
  if (m.container_note) noteLines.push(`<div class="muted-sm mt-sm">${esc(m.container_note)}</div>`);
  if (met && met.unsupported_reason) noteLines.push(`<div class="muted-sm mt-sm text-warn">Weight analysis skipped: ${esc(met.unsupported_reason)}</div>`);
  const noteHtml = noteLines.join("");

  let metaDrawer = "";
  const dqCfg = typeof m.ditquant_config === "string" && m.ditquant_config.trim() ? m.ditquant_config.trim() : "";
  if (dqCfg || prov) {
    const provJson = prov ? JSON.stringify(prov, null, 2) : "";
    const sumLabel = dqCfg ? "Metadata · ditquant_config (YAML)" : "Metadata · ditquant provenance (JSON)";
    let body = "";
    if (dqCfg) {
      body += `<div class="ins-meta-actions">` +
        `<button class="xs" type="button" data-ins-copy-cfg="${idx}" title="Copy embedded ditquant_config YAML">Copy YAML</button>` +
        `<button class="xs primary" type="button" data-ins-load-cfg="${idx}" title="Load into Quantize Editor as an unsaved draft">Load in Quantize →</button>` +
        `</div><pre class="ins-meta-pre">${esc(dqCfg)}</pre>`;
      if (provJson) {
        body += `<details class="drawer mt-sm"><summary>Provenance JSON (ditquant)</summary><div class="drawer-body">` +
          `<div class="ins-meta-actions"><button class="xs" type="button" data-ins-copy-meta="${idx}">Copy JSON</button></div>` +
          `<pre class="ins-meta-pre">${esc(provJson)}</pre></div></details>`;
      }
    } else {
      body += `<div class="ins-meta-actions"><button class="xs" type="button" data-ins-copy-meta="${idx}">Copy JSON</button></div>` +
        `<pre class="ins-meta-pre">${esc(provJson)}</pre>`;
    }
    metaDrawer = `<details class="drawer ins-meta-drawer"><summary>${sumLabel}</summary><div class="drawer-body">${body}</div></details>`;
  }

  return `<div class="ins-model-card${m.is_ref ? " ref" : ""}">
    <div class="ins-model-head">
      <span class="ins-model-name" title="${esc(m.path)}">${esc(m.name)}</span>
      ${m.is_ref ? '<span class="pill cyan">ref</span>' : `<span class="pill">${esc(_modelTag(m, idx, res.models))}</span>`}
      <span class="ins-model-size">${esc(fmtBytes(m.size_bytes))}</span>
      ${patchBtn}
    </div>
    <div class="ins-bar">${segs}</div>
    <div class="ins-model-legend">${legend}</div>
    <div class="ins-model-stats">
      <span class="pill">${m.weight_count} weights</span>
      <span class="pill">${m.quantized_count} quant</span>
      <span class="pill">${m.kept_count} kept</span>
      ${actBits.join("")}
      ${m.anomaly_count ? `<span class="pill err" title="layers with anomalies">⚠ ${m.anomaly_count}</span>` : `<span class="pill ok">✓ no anomalies</span>`}
      ${prefPill}${ggufArch}${provPill}${metBits.join("")}
    </div>
    ${noteHtml}
    ${metaDrawer}
  </div>`;
}

// ---------------------------------------------------------------------------
// Layer comparison tree
// ---------------------------------------------------------------------------
function _shortEntry(e) {
  const f = e.flags || {};
  const baseFmt = (e.format === "fitq" && f.fitq_code) ? `fitq(${f.fitq_code})` : _shortFmt(e.format || "?");
  const parts = [baseFmt];
  const g = e.granularity;
  if (g === "blockwise") parts.push(e.group_size ? `blk${e.group_size}` : "blk");
  else if (g === "per-tensor") parts.push("tensor");
  else if (g === "per-channel") parts.push("chan");
  const ism = f.input_scale_mult;
  if (e.act_quant === "static") parts.push(ism ? `static ${ism}×` : "static");
  else if (e.act_quant === "per-channel") parts.push("ch-scale");
  else if (e.act_quant === "dynamic") parts.push("dyn");
  if (e.format === "keep" && e.dtype) parts.push(String(e.dtype).toLowerCase());
  return parts.join(" · ");
}

function _cellTip(e) {
  const bits = [`${e.format} (${e.format_source || "?"})`, `${e.dtype} ${(e.shape || []).join("×")}`];
  if (e.granularity) bits.push(`${e.granularity}${e.group_size ? ` ${e.group_size}` : ""}`);
  if (e.act_quant && e.act_quant !== "none") bits.push(`act:${e.act_quant}`);
  const f = e.flags || {};
  if (f.fitq_code) bits.push(`code=${f.fitq_code}`);
  if (f.rot_in) bits.push(`rot_in=${f.rot_in}`);
  if (f.rot_out) bits.push(`rot_out=${f.rot_out}`);
  if (f.awq_lite) bits.push("awq_lite");
  if (f.vector_input_scale) bits.push("vector_input_scale");
  if (f.full_precision_mm) bits.push("full_precision_mm");
  if (f.linear_dtype) bits.push(`linear_dtype=${f.linear_dtype}`);
  if (f.input_scale_mult) bits.push(`input_scale=${f.input_scale_mult}×`);
  if (f.has_zeros) bits.push("zeros");
  if (f.has_correction) bits.push("corr");
  if (f.structural_reject) bits.push(`reject:${f.structural_reject}`);
  if ((e.anomalies || []).length) bits.push(`⚠ ${e.anomalies.join(", ")}`);
  return bits.join(" · ");
}

function _entrySig(e) {
  if (!e || e.present === false) return "absent";
  const f = e.flags || {};
  return [
    e.format, e.dtype, e.granularity || "", e.group_size || "", e.act_quant || "",
    Boolean(f.awq_lite), Boolean(f.full_precision_mm), f.linear_dtype || "",
    f.fitq_code || "", f.rot_in || "", f.rot_out || "", f.input_scale_mult || "",
  ].join("|");
}

function _entryCell(e, modelIdx, layerName, baseSig, rowDiff) {
  if (!e || e.present === false) {
    const diffCls = rowDiff && baseSig !== "absent" ? " ins-cell-diff" : "";
    return `<span class="ins-cell missing${diffCls}" title="not present">—</span>`;
  }
  const col = formatColor(e.format);
  const anoms = e.anomalies || [];
  const anom = anoms.length ? `<span class="ins-anom" title="${esc(anoms.join(", "))}">!</span>` : "";
  const badge = _metricBadge(metricForLayer(layerName, modelIdx));
  const isDiffCell = Boolean(rowDiff && modelIdx > 0 && _entrySig(e) !== baseSig);
  const alpha = isDiffCell ? "24%" : "11%";
  const bg = `color-mix(in srgb, ${col} ${alpha}, transparent)`;
  const border = isDiffCell ? `;border-left-color:${col}` : "";
  return `<span class="ins-cell${anoms.length ? " has-anom" : ""}${isDiffCell ? " ins-cell-diff" : ""}" ` +
    `style="background:${bg}${border}" title="${esc(_cellTip(e))}">` +
    `<span class="ins-fmt" style="color:${col}">${esc(_shortEntry(e))}</span>${anom}${badge}</span>`;
}

function _groupCell(counts, baseTopFmt, rowDiff, modelIdx) {
  const entries = Object.entries(counts || {}).sort((a, b) => b[1] - a[1]);
  if (!entries.length) return `<span class="ins-cell missing">—</span>`;
  const [fmt, n] = entries[0];
  const lbl = fmt === "absent" ? "absent" : _shortFmt(fmt);
  const tint = buildNodeTintStyle(counts, false, { colorFn: formatColor, labelFn: _shortFmt });
  const isDiffCell = Boolean(rowDiff && modelIdx > 0 && (fmt !== baseTopFmt || entries.length > 1));
  const border = isDiffCell ? `;border-left-color:${formatColor(fmt)}` : "";
  return `<span class="ins-cell ins-gcell${isDiffCell ? " ins-cell-diff" : ""}" ` +
    `style="background:${tint.bg}${border}" title="${esc(entries.map(([k, v]) => `${k}: ${v}`).join(", "))}">` +
    `<span class="ins-fmt" style="color:${formatColor(fmt)}">${esc(lbl)} ×${n}${entries.length > 1 ? " +" : ""}</span></span>`;
}

function _passes(L, { linearOnly, diffOnly, anomaliesOnly, query }) {
  if (linearOnly && !L.is_2d_linear) return false;
  if (diffOnly && !L.diff) return false;
  if (anomaliesOnly && !L.has_anomaly) return false;
  const q = (query || "").trim().toLowerCase();
  if (q) {
    const hay = [L.name, ...L.per_model.map((e) => (e && e.present !== false ? e.format : ""))].join(" ").toLowerCase();
    if (!hay.includes(q)) return false;
  }
  return true;
}

function _buildTree(layers, opts) {
  return buildPrefixTree(layers.filter((L) => _passes(L, opts)), (L) => L.name);
}

function _tally(node, nModels) {
  if (node._tally) return node._tally;
  const info = { count: 0, diff: false, anom: false, perModel: Array.from({ length: nModels }, () => ({})) };
  if (node.leaf) {
    info.count = 1;
    info.diff = Boolean(node.leaf.diff);
    info.anom = Boolean(node.leaf.has_anomaly);
    node.leaf.per_model.forEach((e, i) => {
      const key = e && e.present !== false ? (e.format || "?") : "absent";
      info.perModel[i][key] = (info.perModel[i][key] || 0) + 1;
    });
  }
  for (const ch of node.children.values()) {
    const sub = _tally(ch, nModels);
    info.count += sub.count;
    info.diff = info.diff || sub.diff;
    info.anom = info.anom || sub.anom;
    sub.perModel.forEach((counts, i) => {
      for (const [k, v] of Object.entries(counts)) info.perModel[i][k] = (info.perModel[i][k] || 0) + v;
    });
  }
  node._tally = info;
  return info;
}

function _seedOpen(tree) {
  _openPaths.clear();
  for (const ch of tree.children.values()) {
    if (ch.children.size) _openPaths.add(ch.prefix);
  }
  // Auto-expand directly to the first layer that differs across models (e.g. blocks.0).
  const firstDiff = findFirstLeafInTree(tree, (L) => Boolean(L && L.diff));
  if (firstDiff) {
    expandPathAncestors(_openPaths, firstDiff.prefix);
    return;
  }
  const firstAny = findFirstLeafInTree(tree, () => true);
  if (firstAny) expandPathAncestors(_openPaths, firstAny.prefix);
}

function _groupRow(node, depth, nModels, isOpen, info) {
  const pad = 6 + depth * 12;
  // Combine non-reference (or all if 1 model) format counts for group gradient & stripe, like Quantize Layer Tree.
  const agg = {};
  const srcCounts = info.perModel.length > 1 ? info.perModel.slice(1) : info.perModel;
  for (const cm of srcCounts) {
    for (const [k, v] of Object.entries(cm || {})) agg[k] = (agg[k] || 0) + v;
  }
  const tint = buildNodeTintStyle(agg, false, { colorFn: formatColor, labelFn: _shortFmt });
  const baseTop = Object.entries(info.perModel[0] || {}).sort((a, b) => b[1] - a[1])[0]?.[0] || "";
  const cells = info.perModel.map((counts, i) => _groupCell(counts, baseTop, info.diff, i)).join("");
  const badges = [];
  if (info.diff) badges.push(`<span class="ins-gdiff" title="some layers differ across models">≠</span>`);
  if (info.anom) badges.push(`<span class="ins-anom" title="some layers have anomalies">!</span>`);
  const stripeBg = info.diff ? (tint.stripe || "var(--warn)") : (tint.stripe || "var(--border-strong)");
  return `<div class="lt-row group ins-row${info.diff ? " ins-diff" : ""}" data-ins-toggle="${esc(node.prefix)}" ` +
    `style="padding-left:${pad}px;--ins-n:${nModels};background:${tint.bg || "var(--panel-alt)"}" title="${esc(node.prefix)}${tint.breakdown ? ` (${esc(tint.breakdown)})` : ""}">` +
    `<span class="lt-stripe" style="background:${stripeBg}"></span>` +
    `<span class="ins-namecell"><span class="lt-caret">${isOpen ? "▾" : "▸"}</span><span class="lt-name">${esc(node.key)}</span></span>` +
    `<span class="ins-gcount">${info.count}${badges.join("")}</span>${cells}</div>`;
}

function _leafRow(L, depth, nModels) {
  const pad = 16 + depth * 12;
  const shapeStr = (L.shape || []).join("×");
  const baseSig = _entrySig(L.per_model[0]);
  const cells = L.per_model.map((e, i) => _entryCell(e, i, L.name, baseSig, Boolean(L.diff))).join("");
  const stripeCol = L.has_anomaly
    ? "var(--err)"
    : (L.diff ? "var(--warn)" : formatColor((L.per_model[nModels - 1] || L.per_model[0] || {}).format));
  const diffDot = L.diff ? `<span class="ins-gdiff" title="differs across models">≠</span>` : "";
  return `<div class="lt-row leaf ins-row${L.diff ? " ins-diff" : ""}" data-ins-layer="${esc(L.name)}" style="padding-left:${pad}px;--ins-n:${nModels}" title="${esc(L.name)}">` +
    `<span class="lt-stripe" style="background:${stripeCol}"></span>` +
    `<span class="ins-namecell"><span class="lt-name">${esc(L.name.split(".").pop())}</span>${diffDot}</span>` +
    `<span class="lt-shape ins-shape">${esc(shapeStr)}</span>${cells}</div>`;
}

function _sortValue(L, sort) {
  const vals = [];
  L.per_model.forEach((e, i) => {
    if (!e || e.present === false) return;
    const m = metricForLayer(L.name, i);
    if (!m) return;
    if (sort === "sqnr" && m.sqnr_db !== undefined && m.sqnr_db !== null) vals.push(Number(m.sqnr_db));
    else if (sort === "rel_l2" && m.rel_l2 !== undefined && m.rel_l2 !== null) vals.push(Number(m.rel_l2));
    else if (sort === "h_nmse" && m.nmse !== undefined && m.nmse !== null) vals.push(Number(m.nmse));
  });
  if (!vals.length) return null;
  return sort === "sqnr" ? Math.min(...vals) : Math.max(...vals);
}

export function renderInspectorTree() {
  const res = state.inspector.result;
  const body = $("insTree");
  const legend = $("insLegend");
  if (!body) return;
  if (!res || !Array.isArray(res.layers)) {
    $("insLayerPill").textContent = "0 layers";
    if (legend) legend.innerHTML = "";
    body.innerHTML = `<div class="empty-note">Select one or more checkpoints on the left to inspect.</div>`;
    return;
  }
  const nModels = (res.models || []).length;
  const opts = {
    query: ($("insFilter").value || "").trim(),
    linearOnly: $("insLinearOnly").checked,
    diffOnly: $("insDiffOnly").checked,
    anomaliesOnly: $("insAnomaliesOnly").checked,
  };
  const sort = $("insSort").value || "tree";
  const filtered = res.layers.filter((L) => _passes(L, opts));

  const legendCounts = {};
  for (const L of res.layers) {
    for (const e of L.per_model) {
      if (e && e.present !== false) legendCounts[e.format] = (legendCounts[e.format] || 0) + 1;
    }
  }
  if (legend) {
    legend.innerHTML = Object.entries(legendCounts).sort((a, b) => b[1] - a[1]).map(([fmt, n]) =>
      `<span class="lt-leg-chip"><span class="lt-dot" style="background:${formatColor(fmt)}"></span>${esc(_shortFmt(fmt))} ${n}</span>`
    ).join("");
  }
  const shown = filtered.length;
  $("insLayerPill").textContent = `${shown} / ${res.layers.length} layers · ${res.summary ? res.summary.diff : 0} differ`;
  $("insLayerPill").title = `${(res.models || []).map((m) => m.name).join(" ↔ ")}`;

  if (!shown) {
    body.innerHTML = `<div class="empty-note">${res.layers.length ? "No layers match the filters." : "No layers found."}</div>`;
    return;
  }

  const html = [];
  if (sort !== "tree") {
    const sorted = filtered.slice().sort((a, b) => {
      const va = _sortValue(a, sort);
      const vb = _sortValue(b, sort);
      if (va === null && vb === null) return a.name.localeCompare(b.name);
      if (va === null) return 1;
      if (vb === null) return -1;
      return sort === "sqnr" ? va - vb : vb - va;
    });
    for (const L of sorted) html.push(_leafRow(L, 0, nModels));
  } else {
    const tree = _buildTree(res.layers, opts);
    const seedKey = `${state.inspector.ref}|${state.inspector.candidates.join(",")}|${state.inspector.allTensors}`;
    if (seedKey !== _seededKey) {
      _seededKey = seedKey;
      _seedOpen(tree);
    }
    const forceOpen = Boolean(opts.query);
    const emit = (node, depth) => {
      const isGroup = node.children.size > 0;
      if (isGroup) {
        const info = _tally(node, nModels);
        const isOpen = forceOpen || _openPaths.has(node.prefix);
        html.push(_groupRow(node, depth, nModels, isOpen, info));
        if (isOpen) {
          if (node.leaf) html.push(_leafRow(node.leaf, depth + 1, nModels));
          const kids = [...node.children.values()].sort((a, b) => naturalCompare(a.key, b.key));
          for (const ch of kids) emit(ch, depth + 1);
        }
      } else if (node.leaf) {
        html.push(_leafRow(node.leaf, depth, nModels));
      }
    };
    const top = [...tree.children.values()].sort((a, b) => naturalCompare(a.key, b.key));
    for (const ch of top) emit(ch, 0);
  }
  html.unshift(_headerRow(res.models || []));
  body.innerHTML = html.join("");
}

// ---------------------------------------------------------------------------
// Layer detail drawer
// ---------------------------------------------------------------------------
function _detailModel(m, i, L) {
  const e = L.per_model[i];
  const head = `<div class="ins-det-head"><span class="lt-dot" style="background:${formatColor(e && e.present !== false ? e.format : "absent")}"></span>` +
    `<strong>${esc(m.name)}</strong>${m.is_ref ? ' <span class="pill cyan">ref</span>' : ""}</div>`;
  if (!e || e.present === false) {
    return `<div class="ins-det-col">${head}<div class="muted-sm">not present in this checkpoint</div></div>`;
  }
  const rows = [];
  if (e.raw_name && e.raw_name !== L.name) {
    rows.push(`<div class="ins-kv"><span>raw key</span><span class="muted-sm">${esc(e.raw_name)}</span></div>`);
  }
  rows.push(`<div class="ins-kv"><span>format</span><span style="color:${formatColor(e.format)}">${esc(e.format)} <span class="muted-sm">(${esc(e.format_source || "?")})</span></span></div>`);
  const shapeTxt = (e.shape || []).join("×");
  const logicalTxt = (e.logical_shape || []).join("×");
  rows.push(`<div class="ins-kv"><span>dtype / shape</span><span>${esc(e.dtype)} · ${esc(shapeTxt)}` +
    `${logicalTxt && logicalTxt !== shapeTxt ? ` <span class="muted-sm">(logical ${esc(logicalTxt)})</span>` : ""}</span></div>`);
  if (e.granularity) {
    rows.push(`<div class="ins-kv"><span>granularity</span><span>${esc(e.granularity)}${e.group_size ? ` · group ${esc(String(e.group_size))}` : ""}</span></div>`);
  }
  rows.push(`<div class="ins-kv"><span>act quant</span><span>${esc(e.act_quant || "–")}</span></div>`);
  const flags = e.flags || {};
  const flagBits = [];
  if (flags.fitq_code) flagBits.push(`code=${flags.fitq_code}`);
  if (flags.rot_in) flagBits.push(`rot_in=${flags.rot_in}`);
  if (flags.rot_out) flagBits.push(`rot_out=${flags.rot_out}`);
  if (flags.awq_lite) flagBits.push("awq_lite");
  if (flags.vector_input_scale) flagBits.push("vector_input_scale");
  if (flags.full_precision_mm) flagBits.push("full_precision_mm");
  if (flags.linear_dtype) flagBits.push(`linear_dtype=${flags.linear_dtype}`);
  if (flags.input_scale_mult) flagBits.push(`input_scale=${flags.input_scale_mult}×`);
  if (flags.has_zeros) flagBits.push("has_zeros");
  if (flags.has_correction) flagBits.push("has_correction");
  if (flags.structural_reject) flagBits.push(`rejected: ${flags.structural_reject}`);
  if (flagBits.length) rows.push(`<div class="ins-kv"><span>flags</span><span>${esc(flagBits.join(" · "))}</span></div>`);
  if ((e.anomalies || []).length) {
    rows.push(`<div class="ins-kv"><span>anomalies</span><span class="text-err">${esc(e.anomalies.join(", "))}</span></div>`);
  }
  const scales = Object.entries(e.scales || {});
  const scaleHtml = scales.length
    ? `<table class="ins-scale-tbl"><thead><tr><th>sidecar</th><th>shape</th><th>dtype</th><th>stats</th></tr></thead><tbody>` +
      scales.map(([name, s]) =>
        `<tr><td>${esc(name)}</td><td>${esc((s.shape || []).join("×") || "()")}</td>` +
        `<td>${esc(s.dtype || "")}</td><td>${esc(_statLine(s.stats))}</td></tr>`
      ).join("") + `</tbody></table>`
    : `<div class="muted-sm">no scale sidecars</div>`;
  const cq = e.comfy_quant
    ? `<details class="drawer"><summary>comfy_quant JSON</summary><div class="drawer-body"><pre class="ins-json">${esc(JSON.stringify(e.comfy_quant, null, 2))}</pre></div></details>`
    : "";
  const met = metricForLayer(L.name, i);
  const metHtml = met ? _detailMetrics(met) : "";
  return `<div class="ins-det-col">${head}${rows.join("")}${metHtml}<div class="ins-det-sub">scales</div>${scaleHtml}${cq}</div>`;
}

export function openDetail(layerName) {
  const res = state.inspector.result;
  if (!res || !Array.isArray(res.layers)) return;
  const L = res.layers.find((x) => x.name === layerName);
  if (!L) return;
  state.inspector.selected = layerName;
  const card = $("insDetailCard");
  $("insDetailTitle").textContent = layerName;
  $("insDetailBody").innerHTML = `<div class="ins-detail-grid">` +
    res.models.map((m, i) => _detailModel(m, i, L)).join("") + `</div>`;
  card.classList.remove("hidden");
  if (card.scrollIntoView) card.scrollIntoView({ block: "nearest", behavior: "smooth" });
}

// ---------------------------------------------------------------------------
// Wiring
// ---------------------------------------------------------------------------
export function initInspector() {
  const on = (id, ev, fn) => {
    const el = $(id);
    if (el) el.addEventListener(ev, fn);
  };
  on("insModelFilter", "input", renderInspectorModels);
  on("insRef", "change", () => {
    state.inspector.ref = $("insRef").value || "";
    state.inspector.candidates = state.inspector.candidates.filter((p) => p !== state.inspector.ref);
    renderInspectorModels();
    refreshInspector();
  });
  on("insRefreshModels", "click", () => hooks.loadModels({ refresh: true }));
  on("insAllTensors", "change", () => {
    state.inspector.allTensors = Boolean($("insAllTensors").checked);
    refreshInspector();
  });
  on("insFilter", "input", renderInspectorTree);
  on("insLinearOnly", "change", renderInspectorTree);
  on("insDiffOnly", "change", renderInspectorTree);
  on("insAnomaliesOnly", "change", renderInspectorTree);
  on("insSort", "change", renderInspectorTree);
  on("insExpandBtn", "click", () => {
    const res = state.inspector.result;
    if (!res || !res.layers) return;
    for (const L of res.layers) expandPathAncestors(_openPaths, L.name);
    renderInspectorTree();
  });
  on("insCollapseBtn", "click", () => {
    _openPaths.clear();
    renderInspectorTree();
  });
  on("insDetailClose", "click", () => {
    $("insDetailCard").classList.add("hidden");
    state.inspector.selected = null;
  });
  const sumBox = $("insSummary");
  if (sumBox) {
    sumBox.addEventListener("click", async (ev) => {
      const patchBtn = ev.target.closest("[data-ins-patch]");
      if (patchBtn) {
        const srcPath = patchBtn.dataset.insPatch || "";
        const donorPath = state.inspector.ref && state.inspector.ref !== srcPath ? state.inspector.ref : "";
        hooks.openInPatch(srcPath, donorPath);
        return;
      }
      const copyCfgBtn = ev.target.closest("[data-ins-copy-cfg]");
      if (copyCfgBtn) {
        const m = (state.inspector.result?.models || [])[Number(copyCfgBtn.dataset.insCopyCfg)];
        if (!m || !m.ditquant_config) return;
        const ok = await copyTextToClipboard(m.ditquant_config);
        if (ok) {
          copyCfgBtn.textContent = "Copied ✓";
          setTimeout(() => { copyCfgBtn.textContent = "Copy YAML"; }, 1400);
        } else {
          openMarkdownFallbackModal(m.ditquant_config);
        }
        return;
      }
      const copyMetaBtn = ev.target.closest("[data-ins-copy-meta]");
      if (copyMetaBtn) {
        const m = (state.inspector.result?.models || [])[Number(copyMetaBtn.dataset.insCopyMeta)];
        if (!m || !m.ditquant_meta) return;
        const txt = JSON.stringify(m.ditquant_meta, null, 2);
        const ok = await copyTextToClipboard(txt);
        if (ok) {
          copyMetaBtn.textContent = "Copied ✓";
          setTimeout(() => { copyMetaBtn.textContent = "Copy JSON"; }, 1400);
        } else {
          openMarkdownFallbackModal(txt);
        }
        return;
      }
      const loadCfgBtn = ev.target.closest("[data-ins-load-cfg]");
      if (loadCfgBtn) {
        const m = (state.inspector.result?.models || [])[Number(loadCfgBtn.dataset.insLoadCfg)];
        if (m && m.ditquant_config) {
          await hooks.openConfigInQuantize(m.ditquant_config, m.name);
        }
      }
    });
  }
  const tree = $("insTree");
  if (tree) {
    tree.addEventListener("click", (ev) => {
      const leaf = ev.target.closest("[data-ins-layer]");
      if (leaf) {
        openDetail(leaf.dataset.insLayer);
        return;
      }
      const grp = ev.target.closest("[data-ins-toggle]");
      if (grp) {
        const pref = grp.dataset.insToggle;
        if (_openPaths.has(pref)) _openPaths.delete(pref);
        else _openPaths.add(pref);
        renderInspectorTree();
      }
    });
  }
  on("insLoaderMode", "change", () => {
    renderInspectorDetectedLoaders();
    updateWeightHint();
  });
  on("insLoaders", "input", updateWeightHint);
  on("insLoadersTip", "click", () => $("insLoadersHelp")?.classList.toggle("hidden"));
  on("insUseDetectedLoaders", "click", () => {
    const det = state.inspector.detectedLoaders;
    const specs = ((det && det.items) || []).filter((it) => it.detected && it.scoped_spec).map((it) => it.scoped_spec);
    if (specs.length && $("insLoaders")) {
      $("insLoaders").value = specs.join("; ");
      updateWeightHint();
    }
  });
  on("insRunWeights", "click", () => {
    const ins = state.inspector;
    if (!_canRunWeights()) {
      updateWeightHint();
      return;
    }
    const loaderMode = _insLoaderMode();
    const payload = {
      orig: ins.ref,
      ckpts: [...ins.candidates],
      bundle: $("insBundle").value || null,
      loader_mode: loaderMode,
    };
    if (loaderMode === "custom") {
      const lv = ($("insLoaders")?.value || "").trim();
      if (lv) payload.loaders = lv;
    }
    runWeightCompareJob(payload);
  });
  on("insCancel", "click", () => handleCancel());
  loadInspectorBundles();
  renderInspectorModels();
  renderInspectorDetectedLoaders();
  updateWeightHint();
}

hooks.inspectorMetricsReady = async () => {
  await loadInspectorBundles();
  await loadWeightMetrics();
};
hooks.updateInspectorUI = updateWeightHint;
hooks.restoreInspectorSelection = (meta) => {
  const ins = state.inspector;
  if (!meta || !meta.orig || !Array.isArray(meta.ckpts) || !meta.ckpts.length) return;
  ins.ref = meta.orig;
  ins.candidates = [...meta.ckpts];
  ins.resultId = meta.result_id || ins.resultId || null;
  renderInspectorModels();
  refreshInspector();
};
hooks.openInInspector = (refPath, candPaths = []) => {
  const ins = state.inspector;
  ins.ref = refPath || "";
  ins.candidates = (candPaths || []).filter((p) => p && p !== ins.ref);
  ins.metrics = null;
  renderInspectorModels();
  hooks.showView("inspector");
  refreshInspector();
};
