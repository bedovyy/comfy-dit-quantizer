/**
 * Safetensors Layer Tree viewer & real-time Rule -> Policy matcher.
 *
 * Mirrors `ditquant/policy.py` (`Plan.resolve`, including inline `/regex/`
 * patterns) and `ditquant/selection.py` (`rejected` / `overrides_deny`) on the
 * client so editing a rule recolors every node in the tree instantaneously.
 */
import { api } from "../api.js";
import { $, esc, fmtBytes, state } from "./state.js";

const SHOW_LAYERS_KEY = "dq_show_layers";

const POLICY_COLORS = {
  nvfp4: "var(--lt-nvfp4)",
  int8_tensorwise: "var(--lt-int8)",
  float8_e4m3fn: "var(--lt-fp8-e4m3)",
  float8_e5m2: "var(--lt-fp8-e5m2)",
  convrot_w4a4: "var(--lt-w4a4)",
  asym_w4a8_int8: "var(--lt-w4a8)",
  w3a8_int8: "var(--lt-w3a8)",
  w5a8_int8: "var(--lt-w5a8)",
  w6a8_int8: "var(--lt-w6a8)",
  mxfp8: "var(--lt-mxfp8)",
  keep: "var(--lt-keep)",
  drop: "var(--lt-drop)",
  error: "var(--lt-error)",
  excluded: "var(--lt-excluded)",
};

export function policyColor(policy) {
  return POLICY_COLORS[policy] || "var(--lt-fallback)";
}

function shortPolicyLabel(policy) {
  const map = {
    int8_tensorwise: "int8",
    float8_e4m3fn: "fp8_e4m3",
    float8_e5m2: "fp8_e5m2",
    asym_w4a8_int8: "w4a8",
    convrot_w4a4: "w4a4",
    w3a8_int8: "w3a8",
    w5a8_int8: "w5a8",
    w6a8_int8: "w6a8",
  };
  return map[policy] || policy;
}

/**
 * Split a comma-separated rule pattern input while preserving commas inside `/.../` regexes.
 * Example: `blocks.0, /blocks\.\d{1,2}\./` -> `["blocks.0", "/blocks\\.\\d{1,2}\\./"]`.
 */
export function splitMatchPatterns(raw) {
  const text = String(raw || "");
  const out = [];
  let cur = "";
  let inSlash = false;
  let escaped = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inSlash) {
      cur += ch;
      if (escaped) {
        escaped = false;
      } else if (ch === "\\") {
        escaped = true;
      } else if (ch === "/") {
        inSlash = false;
      }
      continue;
    }
    if (ch === "/" && cur.trim() === "") {
      inSlash = true;
      cur += ch;
    } else if (ch === ",") {
      out.push(cur.trim());
      cur = "";
    } else {
      cur += ch;
    }
  }
  out.push(cur.trim());
  const cleaned = out
    .map((t) => ((t === '""' || t === "''") ? "" : t))
    .filter((p, i, arr) => p !== "" || text.includes('""') || text.includes("''") || arr.length === 1);
  return cleaned.length ? cleaned : [""];
}

export function isSlashRegex(pat) {
  return typeof pat === "string" && pat.length >= 3 && pat.startsWith("/") && pat.endsWith("/");
}

/**
 * Validate regex syntax in all rules of *cfgObj* (both `regex: true` and inline `/.../`).
 */
export function validateRulePatterns(cfgObj) {
  const errs = [];
  if (!cfgObj || !Array.isArray(cfgObj.rules)) return errs;
  const globalRe = Boolean(cfgObj.regex);
  cfgObj.rules.forEach((r, idx) => {
    if (!r || !Array.isArray(r.match)) return;
    const forceRe = r.regex !== undefined ? Boolean(r.regex) : globalRe;
    for (const pat of r.match) {
      if (typeof pat !== "string") continue;
      if (forceRe || isSlashRegex(pat)) {
        const body = forceRe ? pat : pat.slice(1, -1);
        try {
          new RegExp(body);
        } catch (exc) {
          errs.push(`Rule #${idx + 1}: invalid regex ${pat} (${exc.message})`);
        }
      }
    }
  });
  return errs;
}

// ---------------------------------------------------------------------------
// Client-side Plan.resolve + selection.quantizable mirror
// ---------------------------------------------------------------------------
function compilePlan(cfgObj) {
  const scope = Array.isArray(cfgObj?.scope) ? cfgObj.scope.filter((s) => typeof s === "string") : [];
  const globalRe = Boolean(cfgObj?.regex);
  const defPol = String(cfgObj?.default || "keep");
  const rawRules = Array.isArray(cfgObj?.rules) ? cfgObj.rules : [];

  const rules = rawRules.map((r, idx) => {
    const matchList = Array.isArray(r?.match) ? r.match.filter((x) => typeof x === "string") : [];
    const forceRe = r?.regex !== undefined ? Boolean(r.regex) : globalRe;
    const matchers = matchList.map((pat) => {
      if (forceRe || isSlashRegex(pat)) {
        const body = forceRe ? pat : pat.slice(1, -1);
        try {
          const re = new RegExp(body);
          return (name) => re.test(name);
        } catch (_) {
          return () => false;
        }
      }
      return (name) => name.includes(pat);
    });
    const named = matchList.includes("") ? [] : matchList;
    return {
      idx,
      policy: String(r?.policy || "keep"),
      matchers,
      named,
    };
  });

  return { scope, defPol, rules };
}

function overridesDeny(denyTokens, patterns) {
  if (!denyTokens || !denyTokens.length || !patterns || !patterns.length) return false;
  for (const pat of patterns) {
    const low = String(pat).toLowerCase();
    for (const tok of denyTokens) {
      if (low.includes(tok)) return true;
    }
  }
  return false;
}

function resolveLayer(layer, plan) {
  const name = layer.n;
  const wkey = `${name}.weight`;
  const rej = layer.r || null;
  const inScope = !plan.scope.length || plan.scope.some((s) => name.includes(s) || wkey.includes(s));

  // Mirror Plan.is_dropped: named `drop` rules apply even outside scope or on non-2D/small-N weights.
  for (const r of plan.rules) {
    const hit = r.matchers.some((fn) => fn(name) || (r.policy === "drop" && fn(wkey)));
    if (!hit) continue;
    if (r.policy === "drop") {
      if (r.named.length || inScope) {
        return { policy: "drop", reason: null, ruleIdx: r.idx };
      }
      continue;
    }
    if (inScope || (r.policy === "keep" && r.named.length)) {
      break;
    }
  }

  if (rej === "not-2d" || rej === "small-N") {
    return { policy: "excluded", reason: rej, ruleIdx: -1 };
  }
  if (!inScope) {
    return { policy: "keep", reason: "out-of-scope", ruleIdx: -1 };
  }
  let chosen = null;
  let named = [];
  let ruleIdx = -1;
  for (const r of plan.rules) {
    if (r.matchers.some((fn) => fn(name) || (r.policy === "drop" && fn(wkey)))) {
      chosen = r.policy;
      named = r.named;
      ruleIdx = r.idx;
      break;
    }
  }
  if (chosen === null) {
    chosen = plan.defPol;
  }
  if (chosen === "keep" || chosen === "drop" || chosen === "error") {
    return { policy: chosen, reason: null, ruleIdx };
  }
  // Structural defaults (`selection.quantizable`)
  if (rej === "not-in-indexed-block") {
    if (!named.length) return { policy: "excluded", reason: rej, ruleIdx };
    if (layer.t && layer.t.length && !overridesDeny(layer.t, named)) {
      return { policy: "excluded", reason: "denylist", ruleIdx };
    }
  }
  if (rej === "denylist" && (!named.length || !overridesDeny(layer.t, named))) {
    return { policy: "excluded", reason: rej, ruleIdx };
  }
  return { policy: chosen, reason: null, ruleIdx };
}

// ---------------------------------------------------------------------------
// Tree construction & proportional gradient styling
// ---------------------------------------------------------------------------
function naturalCompare(a, b) {
  const na = /^\d+$/.test(a);
  const nb = /^\d+$/.test(b);
  if (na && nb) return Number(a) - Number(b);
  if (na !== nb) return na ? -1 : 1;
  return a.localeCompare(b);
}

function buildTree(layers, plan, { quantOnly, query }) {
  const root = { key: "", prefix: "", children: new Map(), leaf: null, counts: {} };
  const q = (query || "").trim().toLowerCase();

  for (const layer of layers) {
    const res = resolveLayer(layer, plan);
    if (quantOnly && (layer.r === "not-2d" || layer.r === "small-N")) continue;
    if (q && !layer.n.toLowerCase().includes(q) && !res.policy.toLowerCase().includes(q)) continue;

    const parts = layer.n.split(".");
    let cur = root;
    let pref = "";
    for (let i = 0; i < parts.length; i++) {
      const seg = parts[i];
      pref = pref ? `${pref}.${seg}` : seg;
      if (!cur.children.has(seg)) {
        cur.children.set(seg, { key: seg, prefix: pref, children: new Map(), leaf: null, counts: {} });
      }
      cur = cur.children.get(seg);
    }
    cur.leaf = { layer, res };
  }

  function tally(node) {
    const counts = {};
    if (node.leaf) {
      const p = node.leaf.res.policy;
      counts[p] = (counts[p] || 0) + 1;
    }
    for (const ch of node.children.values()) {
      const sub = tally(ch);
      for (const [k, v] of Object.entries(sub)) {
        counts[k] = (counts[k] || 0) + v;
      }
    }
    node.counts = counts;
    return counts;
  }
  tally(root);
  return root;
}

function buildNodeTintStyle(counts, isLeaf) {
  // Prefer quantized + keep + error entries over excluded for visual clarity
  const allEntries = Object.entries(counts).filter(([, c]) => c > 0);
  if (!allEntries.length) return { bg: "", stripe: "", breakdown: "" };
  const active = allEntries.filter(([p]) => p !== "excluded");
  const shown = active.length ? active : allEntries;
  shown.sort((a, b) => b[1] - a[1]);
  const total = shown.reduce((s, [, c]) => s + c, 0);
  const breakdown = allEntries
    .sort((a, b) => b[1] - a[1])
    .map(([p, c]) => `${c} ${shortPolicyLabel(p)}`)
    .join(" · ");

  if (shown.length === 1) {
    const [pol] = shown[0];
    const col = policyColor(pol);
    const alpha = isLeaf
      ? (pol === "excluded" ? "var(--lt-excl-leaf-alpha)" : "var(--lt-leaf-alpha)")
      : (pol === "excluded" ? "var(--lt-excl-group-alpha)" : "var(--lt-group-alpha)");
    return {
      bg: `color-mix(in srgb, ${col} ${alpha}, transparent)`,
      stripe: col,
      breakdown,
    };
  }
  // Multi-policy proportional gradient!
  let acc = 0;
  const bgStops = [];
  const stripeStops = [];
  const alpha = isLeaf ? "var(--lt-leaf-alpha)" : "var(--lt-mix-alpha)";
  for (const [pol, c] of shown) {
    const start = (100 * acc) / total;
    acc += c;
    const end = (100 * acc) / total;
    const col = policyColor(pol);
    bgStops.push(`color-mix(in srgb, ${col} ${alpha}, transparent) ${start.toFixed(1)}%`);
    bgStops.push(`color-mix(in srgb, ${col} ${alpha}, transparent) ${end.toFixed(1)}%`);
    stripeStops.push(`${col} ${start.toFixed(1)}%`);
    stripeStops.push(`${col} ${end.toFixed(1)}%`);
  }
  return {
    bg: `linear-gradient(90deg, ${bgStops.join(", ")})`,
    stripe: `linear-gradient(180deg, ${stripeStops.join(", ")})`,
    breakdown,
  };
}

// ---------------------------------------------------------------------------
// State & Rendering
// ---------------------------------------------------------------------------
const _openPaths = new Set();
let _seededForModel = "";
let _loadSeq = 0;
let _onAddRule = null;

function isPanelWanted() {
  try {
    const v = localStorage.getItem(SHOW_LAYERS_KEY);
    return v === null ? true : v === "1";
  } catch (_) {
    return true;
  }
}

function setPanelWanted(on) {
  try {
    localStorage.setItem(SHOW_LAYERS_KEY, on ? "1" : "0");
  } catch (_) {}
}

export function syncLayerPaneVisibility() {
  const wanted = isPanelWanted();
  const isGui = state.qCfgMode === "gui";
  const show = wanted && isGui;
  $("qLayerTreePane").classList.toggle("hidden", !show);
  $("toggleLayersBtn").classList.toggle("active-toggle", wanted);
}

function seedDefaultOpenPaths(tree) {
  _openPaths.clear();
  // Open root-level containers (depth 0 & 1) so indexed blocks are immediately visible
  for (const ch of tree.children.values()) {
    if (ch.children.size > 0) {
      _openPaths.add(ch.prefix);
      if (ch.children.size <= 3) {
        for (const grand of ch.children.values()) {
          if (grand.children.size > 0) _openPaths.add(grand.prefix);
        }
      }
    }
  }
}

export async function loadModelLayers(modelPath) {
  const pane = $("qLayerTreePane");
  if (!pane) return;
  syncLayerPaneVisibility();
  if (!modelPath) {
    state.modelLayers = null;
    renderLayerTree();
    return;
  }
  if (state.layerCache.has(modelPath)) {
    state.modelLayers = state.layerCache.get(modelPath);
    if (_seededForModel !== modelPath) {
      _seededForModel = modelPath;
      _openPaths.clear();
    }
    renderLayerTree();
    return;
  }
  const seq = ++_loadSeq;
  $("ltSummaryPill").textContent = "loading…";
  $("ltBody").innerHTML = `<div class="empty-note">Reading safetensors header…</div>`;
  try {
    const data = await api.getModelLayers(modelPath, $("config").value || "");
    if (seq !== _loadSeq) return;
    state.layerCache.set(modelPath, data);
    state.modelLayers = data;
    _seededForModel = modelPath;
    _openPaths.clear();
    renderLayerTree();
  } catch (err) {
    if (seq !== _loadSeq) return;
    state.modelLayers = null;
    $("ltSummaryPill").textContent = "error";
    $("ltBody").innerHTML = `<div class="empty-note text-err">${esc(err.message)}</div>`;
  }
}

export function renderLayerTree() {
  const data = state.modelLayers;
  const body = $("ltBody");
  const legend = $("ltLegend");
  if (!body || !legend) return;

  if (!data || !Array.isArray(data.layers)) {
    $("ltSummaryPill").textContent = "no model";
    legend.innerHTML = "";
    body.innerHTML = `<div class="empty-note">Select a source model on the left to inspect its safetensors layers and live rule colors.</div>`;
    return;
  }

  const plan = compilePlan(state.cfgObj);
  const quantOnly = $("ltQuantOnly").checked;
  const query = ($("ltFilter").value || "").trim();
  const tree = buildTree(data.layers, plan, { quantOnly, query });

  if (!_openPaths.size && !query) {
    seedDefaultOpenPaths(tree);
  }

  const totalShown = Object.values(tree.counts).reduce((s, c) => s + c, 0);
  const dropCount = tree.counts.drop || 0;
  const quantCount = Object.entries(tree.counts)
    .filter(([p]) => p !== "keep" && p !== "drop" && p !== "excluded" && p !== "error")
    .reduce((s, [, c]) => s + c, 0);
  $("ltSummaryPill").textContent = dropCount
    ? `${quantCount}/${totalShown} quant · ${dropCount} drop`
    : `${quantCount}/${totalShown} quant`;
  $("ltSummaryPill").title = `${data.name} (${fmtBytes(data.size_bytes)}) · ${data.weight_count} weight tensors`;

  const legendEntries = Object.entries(tree.counts)
    .filter(([, c]) => c > 0)
    .sort((a, b) => b[1] - a[1]);
  legend.innerHTML = legendEntries
    .map(([pol, cnt]) => {
      const col = policyColor(pol);
      return `<span class="lt-leg-chip" title="${esc(pol)}: ${cnt} layer(s)">` +
        `<span class="lt-dot" style="background:${col}"></span>` +
        `<span>${esc(shortPolicyLabel(pol))} ${cnt}</span></span>`;
    })
    .join("");

  if (!tree.children.size) {
    body.innerHTML = `<div class="empty-note">No layers match filter.</div>`;
    return;
  }

  const forceOpen = Boolean(query);
  const html = [];

  function emitNode(node, depth) {
    const isGroup = node.children.size > 0;
    const total = Object.values(node.counts).reduce((s, c) => s + c, 0);
    const tint = buildNodeTintStyle(node.counts, !isGroup);
    const pad = 4 + depth * 12;

    if (isGroup) {
      const isOpen = forceOpen || _openPaths.has(node.prefix);
      const activePols = Object.keys(node.counts).filter((p) => p !== "excluded");
      const badgeText = activePols.length === 1
        ? `${shortPolicyLabel(activePols[0])} · ${total}`
        : (activePols.length > 1 ? `mixed · ${total}` : `${total}`);
      html.push(
        `<div class="lt-row group" data-lt-toggle="${esc(node.prefix)}" title="${esc(node.prefix)} (${esc(tint.breakdown)})" ` +
        `style="padding-left:${pad}px;background:${tint.bg}">` +
        `<span class="lt-stripe" style="background:${tint.stripe}"></span>` +
        `<span class="lt-caret">${isOpen ? "▾" : "▸"}</span>` +
        `<span class="lt-name">${esc(node.key)}</span>` +
        `<span class="lt-badge">${esc(badgeText)}</span>` +
        `<button class="lt-add-btn" type="button" data-lt-add="${esc(node.prefix)}" title="Add rule matching '${esc(node.prefix)}'">+</button>` +
        `</div>`
      );
      if (isOpen) {
        const sorted = [...node.children.values()].sort((a, b) => naturalCompare(a.key, b.key));
        for (const ch of sorted) emitNode(ch, depth + 1);
      }
    } else if (node.leaf) {
      const { layer, res } = node.leaf;
      const shapeStr = (layer.s || []).join("×");
      const polLbl = res.policy === "excluded" ? (res.reason || "skip") : shortPolicyLabel(res.policy);
      const col = policyColor(res.policy);
      const tip = `${layer.n} [${shapeStr} ${layer.d}] → ${res.policy}${res.reason ? ` (${res.reason})` : ""}`;
      const leafCls = res.policy === "excluded" ? " excl" : (res.policy === "drop" ? " dropped" : "");
      html.push(
        `<div class="lt-row leaf${leafCls}" title="${esc(tip)}" ` +
        `style="padding-left:${pad + 10}px;background:${tint.bg}">` +
        `<span class="lt-stripe" style="background:${col}"></span>` +
        `<span class="lt-name">${esc(node.key)}</span>` +
        `<span class="lt-shape">${esc(shapeStr)}</span>` +
        `<span class="lt-pol" style="color:${col}">${esc(polLbl)}</span>` +
        `<button class="lt-add-btn" type="button" data-lt-add="${esc(node.prefix)}" title="Add rule matching '${esc(node.prefix)}'">+</button>` +
        `</div>`
      );
    }
  }

  const top = [...tree.children.values()].sort((a, b) => naturalCompare(a.key, b.key));
  for (const ch of top) emitNode(ch, 0);
  body.innerHTML = html.join("");

  body.querySelectorAll("[data-lt-toggle]").forEach((row) => {
    row.addEventListener("click", (e) => {
      if (e.target.closest("[data-lt-add]")) return;
      const pref = row.dataset.ltToggle;
      if (_openPaths.has(pref)) _openPaths.delete(pref);
      else _openPaths.add(pref);
      renderLayerTree();
    });
  });
  body.querySelectorAll("[data-lt-add]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (_onAddRule) _onAddRule(btn.dataset.ltAdd);
    });
  });
}

export function initLayerTree({ onAddRule } = {}) {
  _onAddRule = onAddRule || null;
  syncLayerPaneVisibility();

  $("toggleLayersBtn").addEventListener("click", () => {
    setPanelWanted(!isPanelWanted());
    syncLayerPaneVisibility();
    if (isPanelWanted() && state.qSelectedModel && !state.modelLayers) {
      loadModelLayers(state.qSelectedModel);
    }
  });
  $("ltCloseBtn").addEventListener("click", () => {
    setPanelWanted(false);
    syncLayerPaneVisibility();
  });
  $("ltFilter").addEventListener("input", renderLayerTree);
  $("ltQuantOnly").addEventListener("change", renderLayerTree);
  $("ltExpandBtn").addEventListener("click", () => {
    const data = state.modelLayers;
    if (!data || !data.layers) return;
    for (const l of data.layers) {
      const parts = l.n.split(".");
      let pref = "";
      for (let i = 0; i < parts.length - 1; i++) {
        pref = pref ? `${pref}.${parts[i]}` : parts[i];
        _openPaths.add(pref);
      }
    }
    renderLayerTree();
  });
  $("ltCollapseBtn").addEventListener("click", () => {
    _openPaths.clear();
    // Keep only top-level prefix closed so everything collapses cleanly
    const data = state.modelLayers;
    if (data && data.layers && data.layers.length) {
      // Keep sentinel so renderLayerTree doesn't re-seed defaults
      _openPaths.add("\0collapsed");
    }
    renderLayerTree();
  });
}
