/**
 * Zero-requantization Checkpoint Patcher view.
 *
 * Inspects a safetensors checkpoint's per-layer modifiability (including
 * AWQ-Lite `pre_quant_scale` locks and ComfyUI `.comfy_quant` runtime flags),
 * builds an ordered patch pipeline with live zero-disk-write dry-run preview,
 * and streams the patched checkpoint via `main.py patch`.
 */
import { api } from "../api.js";
import { $, esc, fillModelSelect, fmtBytes, fmtCompactNum, hooks, renderPreflight, renderTimeEstBox, state } from "./state.js";
import {
  buildNodeTintStyle, buildPrefixTree, expandPathAncestors, findFirstLeafInTree,
  fmtParams, fmtPct, layerParamCount, naturalCompare, policyColor, shortPolicyLabel,
  splitMatchPatterns,
} from "./layers.js";
import { confirmOverwrite, confirmPatchSave, showErrorModal } from "./modals.js";
import { handleCancel, runPatchJob } from "./jobs.js";

let _inspectSeq = 0;
let _inspectAbort = null;
let _previewTimer = null;
let _previewSeq = 0;
let _previewAbort = null;
let _bundles = [];
const _openPaths = new Set();
let _seededSrc = "";

const OP_DEFS = {
  input_scale_mult: {
    label: "Multiply input_scale (×)",
    needsMatch: true,
    matchPlaceholder: "all layers (or substring, /regex/)",
    defaults: () => ({ op: "input_scale_mult", match: "", factor: 1.1 }),
  },
  input_scale_set: {
    label: "Set input_scale (=)",
    needsMatch: true,
    matchPlaceholder: "layer substring or /regex/",
    defaults: () => ({ op: "input_scale_set", match: "", value: 0.05 }),
  },
  input_scale_drop: {
    label: "Drop input_scale (→ dynamic)",
    needsMatch: true,
    matchPlaceholder: "all layers (or substring, /regex/)",
    defaults: () => ({ op: "input_scale_drop", match: "" }),
  },
  input_scale_inject: {
    label: "Inject input_scale (from cache)",
    needsMatch: true,
    matchPlaceholder: "all layers (or substring, /regex/)",
    needsBundle: true,
    defaults: () => ({ op: "input_scale_inject", match: "", mult: 1.0 }),
  },
  full_precision_mm: {
    label: "comfy_quant: full_precision_matrix_mult",
    needsMatch: true,
    matchPlaceholder: "e.g. blocks.0, /mlp\\.down/",
    defaults: () => ({ op: "full_precision_mm", match: "", value: true }),
  },
  linear_dtype: {
    label: "comfy_quant: linear_dtype (convrot_w4a4)",
    needsMatch: true,
    matchPlaceholder: "all convrot_w4a4 (or substring, /regex/)",
    defaults: () => ({ op: "linear_dtype", match: "", value: "int8" }),
  },
  replace: {
    label: "Replace layers from donor",
    needsMatch: true,
    matchPlaceholder: "e.g. blocks.0, /attn\\.q_proj/",
    needsDonor: true,
    defaults: () => ({ op: "replace", match: "blocks.0" }),
  },
  drop: {
    label: "Drop layers / tensors",
    needsMatch: true,
    requireMatch: true,
    matchPlaceholder: "required: e.g. last.down, last.up",
    defaults: () => ({ op: "drop", match: "" }),
  },
  downcast_fp32: {
    label: "Downcast unquantized FP32",
    needsMatch: true,
    matchPlaceholder: "all plain FP32 (or substring, /regex/)",
    defaults: () => ({ op: "downcast_fp32", match: "", dtype: "bf16" }),
  },
  rename_prefix: {
    label: "Rename key prefix",
    needsMatch: false,
    defaults: () => ({ op: "rename_prefix", old: "net.", new: "model.diffusion_model." }),
  },
};

const _fmtNum = (v) => fmtCompactNum(v, 5);

function _parseMatchField(raw) {
  const s = String(raw || "").trim();
  if (!s) return [];
  return splitMatchPatterns(s).filter((p) => p !== "");
}

function _serializeOps() {
  return state.patch.ops.map((row) => {
    const base = { op: row.op };
    const def = OP_DEFS[row.op];
    if (def && def.needsMatch) {
      const m = _parseMatchField(row.match);
      if (m.length) base.match = m;
    }
    if (row.op === "input_scale_mult") base.factor = Number(row.factor);
    else if (row.op === "input_scale_set") base.value = Number(row.value);
    else if (row.op === "input_scale_inject") base.mult = Number(row.mult);
    else if (row.op === "full_precision_mm") base.value = Boolean(row.value);
    else if (row.op === "linear_dtype") base.value = String(row.value || "int8");
    else if (row.op === "downcast_fp32") base.dtype = String(row.dtype || "bf16");
    else if (row.op === "rename_prefix") {
      base.old = String(row.old || "");
      base.new = String(row.new || "");
    }
    return base;
  });
}

function _autoDstName() {
  const srcPath = state.patch.src;
  if (!srcPath) return "quantized/model-patched.safetensors";
  const m = state.models.find((x) => x.path === srcPath);
  const name = (m && m.name) || srcPath.split("/").pop() || "model.safetensors";
  const base = name.split("/").pop() || name;
  const stem = base.replace(/\.safetensors$/i, "");
  return `quantized/${stem}-patched.safetensors`;
}

function _effectiveDstRaw() {
  const v = ($("patchDst")?.value || "").trim();
  return v || _autoDstName();
}

function _safetensorsModels() {
  return (state.models || []).filter((m) => !String(m.name || "").toLowerCase().endsWith(".gguf"));
}

// ---------------------------------------------------------------------------
// Model & calibration cache selectors
// ---------------------------------------------------------------------------
export function renderPatchModels() {
  const srcSel = $("patchSrc");
  const donorSel = $("patchDonor");
  if (!srcSel || !donorSel) return;
  const q = ($("patchModelFilter")?.value || "").trim().toLowerCase();
  const all = _safetensorsModels();
  const filtered = q
    ? all.filter((m) => m.name.toLowerCase().includes(q) || m.path.toLowerCase().includes(q))
    : all;

  fillModelSelect(srcSel, filtered, state.patch.src, {
    emptyLabel: "(select safetensors checkpoint)",
    allModels: all,
  });
  fillModelSelect(donorSel, filtered, state.patch.donor, {
    emptyLabel: "(none — needed for layer replacement)",
    allModels: all,
  });
  updateDstPlaceholder();
}

export async function refreshPatchBundles(knownData = null) {
  const sel = $("patchBundle");
  if (!sel) return;
  try {
    const data = knownData || await api.listHessians();
    _bundles = (data && data.files) || [];
  } catch (_) {
    _bundles = [];
  }
  const prev = state.patch.bundle || sel.value || "";
  sel.innerHTML = "";
  const o0 = document.createElement("option");
  o0.value = "";
  o0.textContent = _bundles.length ? "(none — needed for input_scale inject)" : "(no calibration caches found)";
  sel.appendChild(o0);

  for (const f of _bundles) {
    const o = document.createElement("option");
    o.value = f.name;
    const tag = f.is_awq ? "[AWQ]" : f.is_cumulative ? "[Hessian·cum]" : "[Hessian]";
    const meta = [f.model, f.n_prompts ? `${f.n_prompts}p` : "", f.layers ? `${f.layers}L` : ""].filter(Boolean).join(" · ");
    o.textContent = `${tag} ${meta || f.name}`;
    o.title = `${f.name} (${fmtBytes(f.size_bytes)})`;
    sel.appendChild(o);
  }
  if (prev && _bundles.some((f) => f.name === prev)) {
    sel.value = prev;
    state.patch.bundle = prev;
  } else {
    sel.value = "";
    state.patch.bundle = "";
  }
}

function updateDstPlaceholder() {
  const inp = $("patchDst");
  const hint = $("patchDstHint");
  if (!inp) return;
  const auto = _autoDstName();
  inp.placeholder = auto;
  if (hint) hint.textContent = inp.value.trim() ? "custom path" : "using auto name";
}

// ---------------------------------------------------------------------------
// Inspection & Live Dry-Run Preview
// ---------------------------------------------------------------------------
async function inspectSelected() {
  const src = state.patch.src;
  const bar = $("patchInspectBar");
  if (!src) {
    _seededSrc = "";
    _openPaths.clear();
    state.patch.info = null;
    state.patch.plan = null;
    state.patch.selected = null;
    renderSummary();
    renderLayerTable();
    renderPlanStrip();
    $("patchDetailCard")?.classList.add("hidden");
    updatePatchUI();
    return;
  }
  const seq = ++_inspectSeq;
  if (_inspectAbort) _inspectAbort.abort();
  _inspectAbort = new AbortController();
  bar?.classList.remove("hidden");
  try {
    const res = await api.inspectPatch(
      { src, donor: state.patch.donor || null, bundle: state.patch.bundle || null },
      { signal: _inspectAbort.signal }
    );
    if (seq !== _inspectSeq) return;
    state.patch.info = res;
    renderSummary();
    renderLayerTable();
    if (state.patch.selected) openPatchDetail(state.patch.selected, { scroll: false });
    schedulePreview(0);
  } catch (err) {
    if (err && err.name === "AbortError") return;
    if (seq !== _inspectSeq) return;
    state.patch.info = null;
    state.patch.plan = null;
    $("patchSummaryCard").innerHTML = `<div class="preflight err"><strong>Inspect failed</strong><ul><li>${esc(err.message)}</li></ul></div>`;
    renderLayerTable();
    updatePatchUI();
  } finally {
    if (seq === _inspectSeq) bar?.classList.add("hidden");
  }
}

function schedulePreview(delayMs = 160) {
  if (_previewTimer) clearTimeout(_previewTimer);
  _previewTimer = setTimeout(() => {
    _previewTimer = null;
    runPreview();
  }, delayMs);
}

async function runPreview() {
  const src = state.patch.src;
  if (!src || !state.patch.info) {
    state.patch.plan = null;
    renderPlanStrip();
    renderOpsList();
    renderLayerTable();
    updatePatchUI();
    return;
  }
  const ops = _serializeOps();
  const preErrs = validateOpsClient(ops);
  if (preErrs.length) {
    state.patch.plan = null;
    renderPlanStrip();
    renderOpsList();
    renderLayerTable();
    updatePatchUI();
    return;
  }
  const seq = ++_previewSeq;
  if (_previewAbort) _previewAbort.abort();
  _previewAbort = new AbortController();
  try {
    const plan = await api.previewPatch(
      {
        src,
        donor: state.patch.donor || null,
        bundle: state.patch.bundle || null,
        dst: _effectiveDstRaw(),
        ops,
      },
      { signal: _previewAbort.signal }
    );
    if (seq !== _previewSeq) return;
    state.patch.plan = plan;
    if (Array.isArray(plan.argv) && $("patchCmdPreview")) {
      $("patchCmdPreview").textContent = plan.argv.join(" ");
    }
    renderPlanStrip();
    renderOpsList();
    renderLayerTable();
    if (state.patch.selected) openPatchDetail(state.patch.selected, { scroll: false });
    updatePatchUI();
  } catch (err) {
    if (err && err.name === "AbortError") return;
    if (seq !== _previewSeq) return;
    state.patch.plan = { ok: false, error: err.message };
    renderPlanStrip();
    updatePatchUI();
  }
}

function validateOpsClient(ops) {
  const errs = [];
  for (let i = 0; i < ops.length; i++) {
    const o = ops[i];
    const tag = `Op #${i + 1} (${o.op})`;
    if (o.op === "input_scale_mult" && (!Number.isFinite(o.factor) || o.factor <= 0)) {
      errs.push(`${tag}: factor must be > 0`);
    } else if (o.op === "input_scale_set" && (!Number.isFinite(o.value) || o.value <= 0)) {
      errs.push(`${tag}: value must be > 0`);
    } else if (o.op === "input_scale_inject") {
      if (!Number.isFinite(o.mult) || o.mult <= 0) errs.push(`${tag}: mult must be > 0`);
      if (!state.patch.bundle) errs.push(`${tag}: select a Calibration Cache on the left`);
    } else if (o.op === "replace" && !state.patch.donor) {
      errs.push(`${tag}: select a Donor Checkpoint on the left`);
    } else if (o.op === "drop" && (!o.match || !o.match.length)) {
      errs.push(`${tag}: match pattern is required (refuses to drop entire model)`);
    } else if (o.op === "rename_prefix" && !o.old) {
      errs.push(`${tag}: 'old' prefix cannot be empty`);
    }
  }
  return errs;
}

// ---------------------------------------------------------------------------
// Summary, Ops Editor, Plan Strip, Layer Table & Detail Drawer
// ---------------------------------------------------------------------------
function renderSummary() {
  const box = $("patchSummaryCard");
  if (!box) return;
  const info = state.patch.info;
  if (!info || !info.ok) {
    box.innerHTML = `<div class="muted">Select a safetensors checkpoint on the left to inspect which parameters can be modified without re-quantizing.</div>`;
    return;
  }
  const s = info.summary || {};
  const fmts = Object.entries(s.format_counts || {})
    .map(([k, n]) => `<span class="lt-leg-chip"><span class="lt-dot" style="background:${policyColor(k)}"></span>${esc(k)} ${n}</span>`)
    .join("");

  const pills = [
    `<span class="pill">${esc(fmtBytes(info.size_bytes))}</span>`,
    `<span class="pill">${s.total_layers} layers (${s.quantized_layers} quant)</span>`,
    `<span class="pill cyan" title="Layers with static input_scale / formats supporting input_scale (nvfp4, fp8)">input_scale: ${s.with_input_scale}/${s.input_scale_capable}</span>`,
    s.awq_layers > 0
      ? `<span class="pill violet" title="AWQ-Lite pre_quant_scale is baked into weights (locked). input_scale multiply/drop/full_precision_mm are safe; input_scale inject requires an AWQ cache (*-awq.safetensors).">AWQ-locked: ${s.awq_layers}</span>`
      : `<span class="pill ok">No AWQ lock</span>`,
    s.full_precision_mm_layers > 0
      ? `<span class="pill warn">full_precision_mm: ${s.full_precision_mm_layers}</span>`
      : "",
    s.convrot_w4a4_layers > 0
      ? `<span class="pill accent">convrot_w4a4: ${s.convrot_w4a4_layers} (linear_dtype editable)</span>`
      : "",
    s.fp32_plain_tensors > 0
      ? `<span class="pill">plain FP32: ${s.fp32_plain_tensors}</span>`
      : "",
  ].filter(Boolean);

  const extra = [];
  if (info.donor) {
    extra.push(`<span class="pill ok">donor aligned: ${info.donor.matched_layers}/${s.total_layers}</span>`);
  }
  if (info.bundle) {
    const b = info.bundle;
    const bCls = b.kind === "awq" ? "violet" : "cyan";
    const bWarn = (s.awq_layers > 0 && b.kind !== "awq")
      ? ` <span class="pill warn" title="Plain Hessian bundles cannot inject input_scale onto AWQ-Lite layers">⚠ Hessian bundle blocked on ${s.awq_layers} AWQ layers</span>`
      : "";
    extra.push(`<span class="pill ${bCls}">cache (${esc(b.kind)}): ${b.matched_layers}/${s.total_layers} matched</span>${bWarn}`);
  }

  box.innerHTML = `
    <div class="card-head row-wrap">
      <div class="flex-row row-wrap">
        <h2>${esc(info.name)}</h2>
        <span class="pill">${esc(info.container)}</span>
      </div>
      <div class="lt-legend">${fmts}</div>
    </div>
    <div class="pills compact">${pills.join("")}${extra.join("")}</div>`;
}

function renderOpsList() {
  const box = $("patchOpsList");
  if (!box) return;
  const ops = state.patch.ops;
  if (!ops.length) {
    box.innerHTML = `<div class="empty-note">No patch operations yet. Use a quick action above or click <strong>+ Add Operation</strong>.</div>`;
    return;
  }
  const planOps = (state.patch.plan && state.patch.plan.ok && state.patch.plan.ops) || [];
  box.innerHTML = ops.map((row, idx) => {
    const def = OP_DEFS[row.op] || OP_DEFS.input_scale_mult;
    const rep = planOps[idx];
    let statPill = "";
    if (rep) {
      if (rep.blocked && rep.blocked.length) {
        const first = rep.blocked[0];
        statPill = `<span class="pill warn" title="${esc(`${first.layer}: ${first.reason}`)}">${rep.applied} ok · ${rep.blocked.length} blocked</span>`;
      } else if (rep.applied > 0) {
        statPill = `<span class="pill ok">${rep.applied} applied</span>`;
      } else {
        statPill = `<span class="pill">0 changes</span>`;
      }
    }
    const opOpts = Object.entries(OP_DEFS)
      .map(([k, d]) => `<option value="${esc(k)}"${k === row.op ? " selected" : ""}>${esc(d.label)}</option>`)
      .join("");

    let paramHtml = "";
    if (row.op === "input_scale_mult") {
      paramHtml = `<label class="patch-inline-fld"><span>factor</span><input type="number" step="0.05" min="0.001" data-op-param="factor" value="${esc(row.factor)}"></label>`;
    } else if (row.op === "input_scale_set") {
      paramHtml = `<label class="patch-inline-fld"><span>value</span><input type="number" step="any" min="0" data-op-param="value" value="${esc(row.value)}"></label>`;
    } else if (row.op === "input_scale_inject") {
      paramHtml = `<label class="patch-inline-fld"><span>mult</span><input type="number" step="0.05" min="0.001" data-op-param="mult" value="${esc(row.mult)}"></label>`;
    } else if (row.op === "full_precision_mm") {
      paramHtml = `<label class="patch-inline-fld"><span>value</span><select data-op-param="value"><option value="true"${row.value ? " selected" : ""}>true (BF16/FP16 MM)</option><option value="false"${!row.value ? " selected" : ""}>false (quantized MM)</option></select></label>`;
    } else if (row.op === "linear_dtype") {
      paramHtml = `<label class="patch-inline-fld"><span>dtype</span><select data-op-param="value"><option value="int8"${row.value === "int8" ? " selected" : ""}>int8 (W4A8)</option><option value="int4"${row.value === "int4" ? " selected" : ""}>int4 (W4A4)</option></select></label>`;
    } else if (row.op === "downcast_fp32") {
      paramHtml = `<label class="patch-inline-fld"><span>dtype</span><select data-op-param="dtype"><option value="bf16"${row.dtype === "bf16" ? " selected" : ""}>bf16</option><option value="fp16"${row.dtype === "fp16" ? " selected" : ""}>fp16</option></select></label>`;
    } else if (row.op === "rename_prefix") {
      paramHtml = `<label class="patch-inline-fld"><span>old</span><input type="text" data-op-param="old" value="${esc(row.old || "")}" placeholder="net." spellcheck="false"></label>` +
        `<label class="patch-inline-fld"><span>new</span><input type="text" data-op-param="new" value="${esc(row.new || "")}" placeholder="model.diffusion_model." spellcheck="false"></label>`;
    }

    const matchHtml = def.needsMatch
      ? `<input type="text" class="patch-match-inp" data-op-match value="${esc(row.match || "")}" placeholder="${esc(def.matchPlaceholder || "match pattern")}" spellcheck="false" title="Comma-separated substrings or /regex/. Click + on a layer row below to append.">`
      : "";

    const activeCls = idx === state.patch.activeOpIdx ? " active" : "";
    return `<div class="patch-op-row${activeCls}" data-op-idx="${idx}">
      <span class="patch-op-num">#${idx + 1}</span>
      <select class="patch-op-kind" data-op-kind>${opOpts}</select>
      ${matchHtml}
      <div class="patch-op-params">${paramHtml}</div>
      <div class="patch-op-tail">
        ${statPill}
        <button class="xs" type="button" data-op-up title="Move up"${idx === 0 ? " disabled" : ""}>↑</button>
        <button class="xs" type="button" data-op-dn title="Move down"${idx === ops.length - 1 ? " disabled" : ""}>↓</button>
        <button class="xs danger" type="button" data-op-del title="Remove operation">✕</button>
      </div>
    </div>`;
  }).join("");
}

function renderPlanStrip() {
  const box = $("patchPlanStrip");
  if (!box) return;
  const plan = state.patch.plan;
  if (!plan || !state.patch.ops.length) {
    box.classList.add("hidden");
    box.innerHTML = "";
    return;
  }
  box.classList.remove("hidden");
  if (!plan.ok) {
    box.innerHTML = `<div class="preflight err"><strong>Preview error</strong><ul><li>${esc(plan.error || "invalid plan")}</li></ul></div>`;
    return;
  }
  const s = plan.summary || {};
  const blockedDetails = [];
  for (const r of plan.ops || []) {
    if (r.blocked && r.blocked.length) {
      const sample = r.blocked[0];
      blockedDetails.push(`Op #${r.index + 1} (${r.op}): ${r.blocked.length} blocked — e.g. ${sample.layer}: ${sample.reason}`);
    }
  }
  const t = plan.timing || null;
  const timePill = (t && t.display)
    ? `<span class="pill ${t.slow ? "warn" : (t.confidence === "calibrated" ? "ok" : "cyan")}" title="${esc(t.source || "")}">⏱ ${esc(t.display)}${t.slow ? " (slow)" : ""}</span>`
    : "";
  const bits = [
    `<span class="pill ok">modified: ${s.modified_layers}</span>`,
    s.replaced_layers ? `<span class="pill cyan">replaced: ${s.replaced_layers}</span>` : "",
    s.dropped_layers || s.dropped_bare_tensors
      ? `<span class="pill warn">dropped: ${s.dropped_layers}L${s.dropped_bare_tensors ? ` + ${s.dropped_bare_tensors} bare` : ""}</span>`
      : "",
    s.downcast_tensors ? `<span class="pill accent">downcast FP32: ${s.downcast_tensors}</span>` : "",
    s.blocked_ops ? `<span class="pill err">blocked: ${s.blocked_ops}</span>` : "",
    `<span class="pill">tensors: ${s.src_tensors} → ${s.dst_tensors}</span>`,
    `<span class="pill">est payload: ${esc(fmtBytes(s.est_output_bytes))}</span>`,
    timePill,
  ].filter(Boolean);

  const blockedHtml = blockedDetails.length
    ? `<div class="patch-blocked-note">${blockedDetails.map((b) => `<div>⚠ ${esc(b)}</div>`).join("")}</div>`
    : "";
  box.innerHTML = `<div class="pills compact">${bits.join("")}</div>${blockedHtml}`;
}

function _diffMap() {
  const m = new Map();
  const plan = state.patch.plan;
  if (plan && plan.ok && Array.isArray(plan.layer_diffs)) {
    for (const d of plan.layer_diffs) m.set(d.layer, d);
  }
  return m;
}

const _buildPatchTree = (rows) => buildPrefixTree(rows, (L) => L.name);

function _tallyPatchNode(node, diffs) {
  if (node._tally) return node._tally;
  const info = { count: 0, params: 0, counts: {}, weights: {}, awq: 0, modified: 0, replaced: 0, dropped: 0, blocked: 0 };
  if (node.leaf) {
    const L = node.leaf;
    const d = diffs.get(L.name);
    const fmt = (d && d.status === "replaced" && d.after) ? d.after.format : L.format;
    const sz = layerParamCount(L);
    info.count = 1;
    info.params = sz;
    info.counts[fmt] = 1;
    info.weights[fmt] = sz;
    if (L.has_pre_quant_scale) info.awq = 1;
    if (d) {
      if (d.status === "modified") info.modified = 1;
      else if (d.status === "replaced") info.replaced = 1;
      else if (d.status === "dropped") info.dropped = 1;
      else if (d.status === "blocked") info.blocked = 1;
      if (d.blocked && d.blocked.length && d.status !== "blocked") info.blocked = 1;
    }
  }
  for (const ch of node.children.values()) {
    const sub = _tallyPatchNode(ch, diffs);
    info.count += sub.count;
    info.params += sub.params;
    info.awq += sub.awq;
    info.modified += sub.modified;
    info.replaced += sub.replaced;
    info.dropped += sub.dropped;
    info.blocked += sub.blocked;
    for (const [k, v] of Object.entries(sub.counts)) info.counts[k] = (info.counts[k] || 0) + v;
    for (const [k, v] of Object.entries(sub.weights)) info.weights[k] = (info.weights[k] || 0) + v;
  }
  node._tally = info;
  return info;
}

function _seedPatchOpen(tree, diffs) {
  _openPaths.clear();
  for (const ch of tree.children.values()) {
    if (ch.children.size) _openPaths.add(ch.prefix);
  }
  const firstActive =
    findFirstLeafInTree(tree, (L) => diffs.has(L.name))
    || findFirstLeafInTree(tree, (L) => L.format && L.format !== "keep" && L.format !== "plain")
    || findFirstLeafInTree(tree, () => true);
  if (firstActive) expandPathAncestors(_openPaths, firstActive.prefix);
}

function _patchHeaderRow() {
  return `<div class="lt-row patch-row ins-header" style="padding-left:8px">` +
    `<span class="ins-namecell"><span class="lt-name">Layer</span></span>` +
    `<span>Format</span><span>Shape</span><span>input_scale</span><span>Runtime flags</span><span>Locks / Plan</span>` +
    `</div>`;
}

function _patchGroupRow(node, depth, isOpen, info) {
  const pad = 6 + depth * 12;
  const tint = buildNodeTintStyle(info.weights, false, {
    formatEntry: (p, w, allTot) =>
      `${fmtPct(w, allTot)} ${shortPolicyLabel(p)} (${fmtParams(w)}, ${info.counts[p] || 0})`,
  });
  const topFmts = Object.entries(info.weights).sort((a, b) => b[1] - a[1]);
  const fmtStr = topFmts.length === 1
    ? `${shortPolicyLabel(topFmts[0][0])} ×${info.counts[topFmts[0][0]] || info.count}`
    : (topFmts.length > 1 ? `mixed (${topFmts.slice(0, 2).map(([k, w]) => `${shortPolicyLabel(k)} ${fmtPct(w, info.params)}`).join(", ")}${topFmts.length > 2 ? "…" : ""})` : "–");
  const badges = [];
  if (info.awq) badges.push(`<span class="pill violet">AWQ ×${info.awq}</span>`);
  if (info.modified) badges.push(`<span class="pill ok">mod ${info.modified}</span>`);
  if (info.replaced) badges.push(`<span class="pill cyan">rep ${info.replaced}</span>`);
  if (info.dropped) badges.push(`<span class="pill warn">drop ${info.dropped}</span>`);
  if (info.blocked) badges.push(`<span class="pill err">blk ${info.blocked}</span>`);
  return `<div class="lt-row group patch-row" data-patch-toggle="${esc(node.prefix)}" ` +
    `style="padding-left:${pad}px;background:${tint.bg || "var(--panel-alt)"}" title="${esc(node.prefix)}${tint.breakdown ? ` (${esc(tint.breakdown)})` : ""}">` +
    `<span class="lt-stripe" style="background:${tint.stripe || "var(--border-strong)"}"></span>` +
    `<span class="ins-namecell">` +
      `<span class="lt-caret">${isOpen ? "▾" : "▸"}</span>` +
      `<span class="lt-name">${esc(node.key)}</span>` +
      `<button class="lt-add-btn" type="button" data-patch-add-match="${esc(node.prefix)}" title="Add group '${esc(node.prefix)}' to active op match">+</button>` +
    `</span>` +
    `<span class="muted-sm truncate">${esc(fmtStr)}</span>` +
    `<span class="ins-gcount" title="${info.count} layer${info.count === 1 ? "" : "s"}">${esc(fmtParams(info.params))}</span>` +
    `<span class="muted-sm">–</span>` +
    `<span class="muted-sm">–</span>` +
    `<span class="patch-badges">${badges.join("") || '<span class="muted-sm">–</span>'}</span>` +
    `</div>`;
}

function _patchLeafRow(L, depth, d) {
  const pad = 16 + depth * 12;
  const status = d ? d.status : "unchanged";
  const rowCls = status !== "unchanged" ? ` patch-st-${status}` : "";
  const selCls = state.patch.selected === L.name ? " active" : "";
  const fmtCol = policyColor(L.format);

  let fmtHtml = `<span style="color:${fmtCol};font-weight:600">${esc(shortPolicyLabel(L.format))}</span>`;
  if (d && d.status === "replaced" && d.after && d.after.format !== L.format) {
    fmtHtml += ` → <span style="color:${policyColor(d.after.format)};font-weight:600">${esc(shortPolicyLabel(d.after.format))}</span>`;
  }

  let isHtml;
  const isCap = L.capabilities && L.capabilities.input_scale_set && L.capabilities.input_scale_set.ok;
  const multTag = L.input_scale_mult ? ` <span class="muted-sm">(${esc(L.input_scale_mult)}×)</span>` : "";
  if (L.has_input_scale) {
    isHtml = `<span class="mono">${esc(_fmtNum(L.input_scale_value))}</span>${multTag}`;
  } else if (isCap) {
    isHtml = `<span class="muted-sm">dynamic</span>`;
  } else {
    isHtml = `<span class="muted-sm" title="${esc((L.capabilities?.input_scale_set?.reason) || "")}">n/a</span>`;
  }
  if (d && d.after && (d.after.input_scale !== L.input_scale_value || d.after.has_input_scale !== L.has_input_scale)) {
    const nextM = d.after.input_scale_mult ? ` (${d.after.input_scale_mult}×)` : "";
    const nextStr = d.after.has_input_scale ? `${_fmtNum(d.after.input_scale)}${nextM}` : "dynamic";
    isHtml += ` <span class="text-ok">→ ${esc(nextStr)}</span>`;
  }

  const rBits = [];
  if (L.full_precision_matrix_mult) rBits.push(`<span class="pill warn">fp_mm</span>`);
  if (L.format === "convrot_w4a4") rBits.push(`<span class="pill accent">${esc(L.linear_dtype || "int4")}</span>`);
  if (d && d.after) {
    if (d.after.full_precision_matrix_mult !== L.full_precision_matrix_mult) {
      rBits.push(`<span class="pill ok">→ fp_mm:${d.after.full_precision_matrix_mult ? "on" : "off"}</span>`);
    }
    if (d.after.linear_dtype && d.after.linear_dtype !== L.linear_dtype) {
      rBits.push(`<span class="pill ok">→ ${esc(d.after.linear_dtype)}</span>`);
    }
  }

  const sBits = [];
  if (L.has_pre_quant_scale) {
    sBits.push(`<span class="pill violet" title="AWQ-Lite pre_quant_scale is baked into weights (locked). Injecting input_scale requires an AWQ cache.">AWQ lock</span>`);
  }
  if (status === "modified") sBits.push(`<span class="pill ok" title="${esc((d.changes || []).join("; "))}">modified</span>`);
  else if (status === "replaced") sBits.push(`<span class="pill cyan" title="${esc((d.changes || []).join("; "))}">replaced</span>`);
  else if (status === "dropped") sBits.push(`<span class="pill warn">dropped</span>`);
  else if (status === "blocked") sBits.push(`<span class="pill err" title="${esc((d.blocked || []).join("; "))}">blocked</span>`);
  if (d && d.blocked && d.blocked.length && status !== "blocked") {
    sBits.push(`<span class="pill err" title="${esc(d.blocked.join("; "))}">! blocked</span>`);
  }

  const stripeCol = status === "blocked"
    ? "var(--err)"
    : status === "dropped"
      ? "var(--warn)"
      : status === "replaced"
        ? "var(--cyan)"
        : status === "modified"
          ? "var(--ok)"
          : fmtCol;
  const leafTint = status === "unchanged"
    ? `color-mix(in srgb, ${fmtCol} 10%, transparent)`
    : "";

  return `<div class="lt-row leaf patch-row${rowCls}${selCls}" data-patch-layer="${esc(L.name)}" ` +
    `style="padding-left:${pad}px${leafTint ? `;background:${leafTint}` : ""}" title="${esc(L.name)}">` +
    `<span class="lt-stripe" style="background:${stripeCol}"></span>` +
    `<span class="ins-namecell">` +
      `<span class="lt-name">${esc(L.name.split(".").pop())}</span>` +
      `<button class="lt-add-btn" type="button" data-patch-add-match="${esc(L.name)}" title="Add layer '${esc(L.name)}' to active op match">+</button>` +
    `</span>` +
    `<span class="truncate">${fmtHtml}</span>` +
    `<span class="lt-shape">${esc((L.logical_shape || L.raw_shape || []).join("×"))}</span>` +
    `<span class="truncate">${isHtml}</span>` +
    `<span class="patch-badges">${rBits.join("") || '<span class="muted-sm">default</span>'}</span>` +
    `<span class="patch-badges">${sBits.join("") || '<span class="muted-sm">–</span>'}</span>` +
    `</div>`;
}

function renderLayerTable() {
  const box = $("patchLayerTable");
  const pill = $("patchLayerPill");
  if (!box) return;
  const info = state.patch.info;
  if (!info || !info.ok || !Array.isArray(info.layers)) {
    if (pill) pill.textContent = "0 layers";
    box.innerHTML = `<div class="empty-note">Select a source checkpoint to inspect layer modifiability.</div>`;
    return;
  }

  const q = ($("patchLayerFilter")?.value || "").trim().toLowerCase();
  const onlyChanged = Boolean($("patchOnlyChanged")?.checked);
  const onlyAwq = Boolean($("patchOnlyAwq")?.checked);
  const onlyIs = Boolean($("patchOnlyInputScale")?.checked);
  const diffs = _diffMap();

  const rows = info.layers.filter((L) => {
    if (q && !L.name.toLowerCase().includes(q) && !L.format.toLowerCase().includes(q)) return false;
    if (onlyAwq && !L.has_pre_quant_scale) return false;
    if (onlyIs && !L.has_input_scale) return false;
    if (onlyChanged && !diffs.has(L.name)) return false;
    return true;
  });

  if (pill) pill.textContent = `${rows.length} / ${info.layers.length} layers`;
  if (!rows.length) {
    box.innerHTML = `<div class="empty-note">No layers match the current filter.</div>`;
    return;
  }

  const tree = _buildPatchTree(rows);
  if (_seededSrc !== state.patch.src) {
    _seededSrc = state.patch.src;
    _seedPatchOpen(tree, diffs);
  }
  const forceOpen = Boolean(q || onlyChanged);
  const html = [_patchHeaderRow()];
  const emit = (node, depth) => {
    if (node.children.size > 0) {
      const nInfo = _tallyPatchNode(node, diffs);
      const isOpen = forceOpen || _openPaths.has(node.prefix);
      html.push(_patchGroupRow(node, depth, isOpen, nInfo));
      if (isOpen) {
        if (node.leaf) html.push(_patchLeafRow(node.leaf, depth + 1, diffs.get(node.leaf.name)));
        const kids = [...node.children.values()].sort((a, b) => naturalCompare(a.key, b.key));
        for (const ch of kids) emit(ch, depth + 1);
      }
    } else if (node.leaf) {
      html.push(_patchLeafRow(node.leaf, depth, diffs.get(node.leaf.name)));
    }
  };
  const top = [...tree.children.values()].sort((a, b) => naturalCompare(a.key, b.key));
  for (const ch of top) emit(ch, 0);
  box.innerHTML = html.join("");
}

function openPatchDetail(layerName, { scroll = true } = {}) {
  const info = state.patch.info;
  if (!info || !Array.isArray(info.layers)) return;
  const L = info.layers.find((x) => x.name === layerName);
  if (!L) return;
  state.patch.selected = layerName;
  const card = $("patchDetailCard");
  $("patchDetailTitle").textContent = layerName;

  const caps = L.capabilities || {};
  const cqFlags = caps.comfy_quant_flags || {};
  const capRows = [
    ["input_scale × (mult)", caps.input_scale_mult],
    ["input_scale = (set)", caps.input_scale_set],
    ["input_scale drop (→ dyn)", caps.input_scale_drop],
    ["input_scale inject (cache)", caps.input_scale_inject],
    ["comfy_quant.full_precision_matrix_mult", cqFlags.full_precision_matrix_mult],
    ["comfy_quant.linear_dtype", cqFlags.linear_dtype],
    ["replace from donor", caps.replace_from_donor],
    ["drop layer", caps.drop],
  ];
  const capHtml = capRows.map(([lbl, c]) => {
    const ok = Boolean(c && c.ok);
    const warn = c && c.warning ? ` <span class="text-warn">(${esc(c.warning)})</span>` : "";
    return `<tr>
      <td>${esc(lbl)}</td>
      <td>${ok ? '<span class="pill ok">editable</span>' : '<span class="pill err">blocked</span>'}</td>
      <td>${esc((c && c.reason) || "")}${warn}</td>
    </tr>`;
  }).join("");

  const locked = caps.locked || [];
  const lockHtml = locked.length
    ? locked.map((lk) => `<tr><td class="mono">${esc(lk.key)}</td><td><span class="pill violet">locked</span></td><td>${esc(lk.reason)}</td></tr>`).join("")
    : `<tr><td colspan="3" class="muted-sm">No weight-locked quantization parameters on this layer.</td></tr>`;

  const d = _diffMap().get(layerName);
  const diffBits = [];
  if (d) {
    for (const c of d.changes || []) diffBits.push(`<div class="text-ok">• ${esc(c)}</div>`);
    for (const w of d.warnings || []) diffBits.push(`<div class="text-warn">note: ${esc(w)}</div>`);
    for (const b of d.blocked || []) diffBits.push(`<div class="text-err">blocked: ${esc(b)}</div>`);
  }

  const cqBlock = L.comfy_quant
    ? `<pre class="ins-json">${esc(JSON.stringify(L.comfy_quant, null, 2))}</pre>`
    : `<div class="muted-sm">none (unquantized / plain tensor)</div>`;

  $("patchDetailBody").innerHTML = `
    ${diffBits.length ? `<div class="patch-det-plan">${diffBits.join("")}</div>` : ""}
    <div class="ins-detail-grid">
      <div class="ins-det-col">
        <div class="ins-det-sub">Zero-requant capabilities</div>
        <table class="ins-scale-tbl"><thead><tr><th>Action</th><th>Status</th><th>Detail</th></tr></thead><tbody>${capHtml}</tbody></table>
      </div>
      <div class="ins-det-col">
        <div class="ins-det-sub">Locked parameters (require re-quantization)</div>
        <table class="ins-scale-tbl"><thead><tr><th>Parameter</th><th>State</th><th>Why locked</th></tr></thead><tbody>${lockHtml}</tbody></table>
        <div class="ins-det-sub">comfy_quant JSON (${esc(L.container)})</div>
        ${cqBlock}
      </div>
    </div>`;

  card.classList.remove("hidden");
  renderLayerTable();
  if (scroll && card.scrollIntoView) card.scrollIntoView({ block: "nearest", behavior: "smooth" });
}

// ---------------------------------------------------------------------------
// Pre-flight & Apply
// ---------------------------------------------------------------------------
export function updatePatchUI() {
  const btn = $("patchRunBtn");
  const box = $("patchPreflight");
  if (!btn || !box) return;

  const errs = [];
  const warns = [];
  if (!state.patch.src) {
    errs.push("Select a source safetensors checkpoint.");
  } else if (!state.patch.info || !state.patch.info.ok) {
    errs.push("Waiting for checkpoint inspection.");
  }
  const ops = _serializeOps();
  if (!ops.length) {
    errs.push("Add at least one patch operation.");
  } else {
    errs.push(...validateOpsClient(ops));
  }
  const plan = state.patch.plan;
  if (plan && !plan.ok && plan.error) {
    errs.push(plan.error);
  } else if (plan && plan.ok && plan.summary) {
    const s = plan.summary;
    if (s.blocked_ops > 0) {
      warns.push(`${s.blocked_ops} layer op(s) blocked (see preview badges; non-blocked ops will still apply).`);
    }
    if (!s.has_changes) {
      warns.push("Current operations produce zero changes on this checkpoint.");
    }
  }
  renderPreflight(box, errs, warns, "Ready to patch checkpoint");
  renderTimeEstBox($("patchTimeEstBox"), (plan && plan.ok && plan.timing && ops.length) ? plan.timing : null);
  btn.disabled = state.running || state.refreshingModels || errs.length > 0;
}

async function handleApplyPatch() {
  const ops = _serializeOps();
  if (!state.patch.src || !ops.length) return;
  let dstRaw = _effectiveDstRaw();
  let force = false;
  let checkedDst = null;
  const timing = (state.patch.plan && state.patch.plan.ok) ? (state.patch.plan.timing || null) : null;
  const planSummary = (state.patch.plan && state.patch.plan.ok) ? (state.patch.plan.summary || null) : null;
  try {
    checkedDst = await api.checkDst(dstRaw);
    if (checkedDst && checkedDst.exists) {
      const choice = await confirmOverwrite(checkedDst, { timing });
      if (choice === "cancel") return;
      if (choice === "rename" && checkedDst.rename_normalized) {
        dstRaw = checkedDst.rename_normalized;
        $("patchDst").value = dstRaw;
        updateDstPlaceholder();
        checkedDst = { ...checkedDst, normalized: dstRaw, path: checkedDst.rename_path || checkedDst.path, exists: false };
      } else if (choice === "overwrite") {
        // Allow overwriting even if dst happens to be the source checkpoint (already confirmed).
        force = true;
      }
    } else if (timing && (timing.confirm_save || timing.slow)) {
      const ok = await confirmPatchSave({
        dstNorm: dstRaw,
        dstPath: (checkedDst && checkedDst.path) || dstRaw,
        summary: planSummary,
        timing,
      });
      if (!ok) return;
    }
  } catch (err) {
    showErrorModal({ title: "Output path check failed", errors: [err.message] });
    return;
  }

  await runPatchJob(
    {
      src: state.patch.src,
      donor: state.patch.donor || null,
      bundle: state.patch.bundle || null,
      dst: dstRaw,
      ops,
      force,
    },
    { checkedDst }
  );
}

function addOp(kind = "input_scale_mult") {
  const def = OP_DEFS[kind] || OP_DEFS.input_scale_mult;
  state.patch.ops.push(def.defaults());
  state.patch.activeOpIdx = state.patch.ops.length - 1;
  renderOpsList();
  updatePatchUI();
  schedulePreview(50);
}

export function openInPatch(srcPath, donorPath = "") {
  if (srcPath) state.patch.src = srcPath;
  if (donorPath && donorPath !== srcPath) state.patch.donor = donorPath;
  renderPatchModels();
  hooks.showView("patch");
  refreshPatchBundles();
  inspectSelected();
}

// ---------------------------------------------------------------------------
// Initialization
// ---------------------------------------------------------------------------
export function initPatch() {
  const on = (id, ev, fn) => {
    const el = $(id);
    if (el) el.addEventListener(ev, fn);
  };

  on("patchModelFilter", "input", renderPatchModels);
  on("patchRefreshModels", "click", async () => {
    await Promise.all([hooks.loadModels({ refresh: true }), refreshPatchBundles()]);
  });
  on("patchSrc", "change", () => {
    state.patch.src = $("patchSrc").value || "";
    state.patch.selected = null;
    updateDstPlaceholder();
    inspectSelected();
  });
  on("patchDonor", "change", () => {
    state.patch.donor = $("patchDonor").value || "";
    inspectSelected();
  });
  on("patchBundle", "change", () => {
    state.patch.bundle = $("patchBundle").value || "";
    inspectSelected();
  });
  on("patchDst", "input", () => {
    updateDstPlaceholder();
    schedulePreview(220);
  });

  on("patchAddOpBtn", "click", () => addOp("input_scale_mult"));
  on("patchClearOpsBtn", "click", () => {
    state.patch.ops = [];
    state.patch.activeOpIdx = -1;
    state.patch.plan = null;
    renderOpsList();
    renderPlanStrip();
    renderLayerTable();
    updatePatchUI();
  });

  document.querySelectorAll("[data-patch-quick]").forEach((btn) => {
    btn.addEventListener("click", () => addOp(btn.dataset.patchQuick));
  });

  const opsList = $("patchOpsList");
  if (opsList) {
    opsList.addEventListener("click", (ev) => {
      const rowEl = ev.target.closest("[data-op-idx]");
      if (!rowEl) return;
      const idx = Number(rowEl.dataset.opIdx);
      if (!Number.isFinite(idx) || idx < 0 || idx >= state.patch.ops.length) return;

      if (ev.target.closest("[data-op-del]")) {
        state.patch.ops.splice(idx, 1);
        state.patch.activeOpIdx = Math.min(state.patch.activeOpIdx, state.patch.ops.length - 1);
        renderOpsList();
        updatePatchUI();
        schedulePreview(50);
        return;
      }
      if (ev.target.closest("[data-op-up]") && idx > 0) {
        const tmp = state.patch.ops[idx - 1];
        state.patch.ops[idx - 1] = state.patch.ops[idx];
        state.patch.ops[idx] = tmp;
        state.patch.activeOpIdx = idx - 1;
        renderOpsList();
        schedulePreview(50);
        return;
      }
      if (ev.target.closest("[data-op-dn]") && idx < state.patch.ops.length - 1) {
        const tmp = state.patch.ops[idx + 1];
        state.patch.ops[idx + 1] = state.patch.ops[idx];
        state.patch.ops[idx] = tmp;
        state.patch.activeOpIdx = idx + 1;
        renderOpsList();
        schedulePreview(50);
        return;
      }
      if (state.patch.activeOpIdx !== idx) {
        state.patch.activeOpIdx = idx;
        opsList.querySelectorAll(".patch-op-row").forEach((el) => {
          el.classList.toggle("active", Number(el.dataset.opIdx) === idx);
        });
      }
    });

    opsList.addEventListener("change", (ev) => {
      const rowEl = ev.target.closest("[data-op-idx]");
      if (!rowEl) return;
      const idx = Number(rowEl.dataset.opIdx);
      const item = state.patch.ops[idx];
      if (!item) return;

      if (ev.target.matches("[data-op-kind]")) {
        const nextKind = ev.target.value;
        const prevMatch = item.match || "";
        const fresh = (OP_DEFS[nextKind] || OP_DEFS.input_scale_mult).defaults();
        if (OP_DEFS[nextKind]?.needsMatch && prevMatch) fresh.match = prevMatch;
        state.patch.ops[idx] = fresh;
        state.patch.activeOpIdx = idx;
        renderOpsList();
        updatePatchUI();
        schedulePreview(80);
        return;
      }
      if (ev.target.matches("[data-op-param]")) {
        const key = ev.target.dataset.opParam;
        if (item.op === "full_precision_mm" && key === "value") {
          item.value = ev.target.value === "true";
        } else {
          item[key] = ev.target.value;
        }
        updatePatchUI();
        schedulePreview(120);
      }
    });

    opsList.addEventListener("input", (ev) => {
      const rowEl = ev.target.closest("[data-op-idx]");
      if (!rowEl) return;
      const idx = Number(rowEl.dataset.opIdx);
      const item = state.patch.ops[idx];
      if (!item) return;
      if (ev.target.matches("[data-op-match]")) {
        item.match = ev.target.value;
        updatePatchUI();
        schedulePreview(180);
      } else if (ev.target.matches("[data-op-param]")) {
        const key = ev.target.dataset.opParam;
        item[key] = ev.target.value;
        updatePatchUI();
        schedulePreview(180);
      }
    });
  }

  on("patchLayerFilter", "input", renderLayerTable);
  on("patchOnlyChanged", "change", renderLayerTable);
  on("patchOnlyAwq", "change", renderLayerTable);
  on("patchOnlyInputScale", "change", renderLayerTable);
  on("patchExpandBtn", "click", () => {
    const info = state.patch.info;
    if (!info || !Array.isArray(info.layers)) return;
    for (const L of info.layers) expandPathAncestors(_openPaths, L.name);
    renderLayerTable();
  });
  on("patchCollapseBtn", "click", () => {
    _openPaths.clear();
    renderLayerTable();
  });
  on("patchDetailClose", "click", () => {
    $("patchDetailCard")?.classList.add("hidden");
    state.patch.selected = null;
    renderLayerTable();
  });

  const tblBox = $("patchLayerTable");
  if (tblBox) {
    tblBox.addEventListener("click", (ev) => {
      const addBtn = ev.target.closest("[data-patch-add-match]");
      if (addBtn) {
        ev.stopPropagation();
        const lname = addBtn.dataset.patchAddMatch;
        if (!state.patch.ops.length) addOp("full_precision_mm");
        const idx = state.patch.activeOpIdx >= 0 && state.patch.activeOpIdx < state.patch.ops.length
          ? state.patch.activeOpIdx
          : state.patch.ops.length - 1;
        const op = state.patch.ops[idx];
        if (OP_DEFS[op.op]?.needsMatch) {
          const cur = _parseMatchField(op.match);
          if (!cur.includes(lname)) cur.push(lname);
          op.match = cur.join(", ");
          renderOpsList();
          updatePatchUI();
          schedulePreview(60);
        }
        return;
      }
      const grp = ev.target.closest("[data-patch-toggle]");
      if (grp) {
        const pref = grp.dataset.patchToggle;
        if (_openPaths.has(pref)) _openPaths.delete(pref);
        else _openPaths.add(pref);
        renderLayerTable();
        return;
      }
      const leaf = ev.target.closest("[data-patch-layer]");
      if (leaf) openPatchDetail(leaf.dataset.patchLayer);
    });
  }

  on("patchRunBtn", "click", handleApplyPatch);
  on("patchCancel", "click", handleCancel);
  on("patchGoInspectBtn", "click", () => {
    const saved = state.patch.lastSaved;
    if (!saved || !saved.dstPath) return;
    hooks.openInInspector(saved.src || "", [saved.dstPath]);
  });
  on("patchGoCompareBtn", "click", () => {
    const saved = state.patch.lastSaved;
    if (!saved || !saved.dstPath) return;
    hooks.handoffToCompare({ src: saved.src || "", dstPath: saved.dstPath });
  });

  hooks.updatePatchUI = updatePatchUI;
  renderPatchModels();
  renderOpsList();
  renderSummary();
  renderLayerTable();
  updatePatchUI();
}
