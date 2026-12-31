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

export function layerParamCount(layer) {
  const s = layer && (layer.logical_shape || layer.s || layer.raw_shape || layer.shape);
  if (!Array.isArray(s) || !s.length) return 1;
  let prod = 1;
  for (const d of s) {
    const v = Number(d);
    if (!Number.isFinite(v) || v <= 0) return 1;
    prod *= v;
  }
  return prod;
}

export function fmtParams(n) {
  const v = Number(n || 0);
  if (!Number.isFinite(v) || v <= 0) return "0";
  if (v >= 1e9) return `${(v / 1e9).toFixed(2)}B`;
  if (v >= 1e6) return `${(v / 1e6).toFixed(1)}M`;
  if (v >= 1e3) return `${(v / 1e3).toFixed(1)}K`;
  return String(Math.round(v));
}

export function fmtPct(v, total) {
  if (!total || v <= 0) return "0%";
  const pct = (100 * v) / total;
  if (pct < 0.1) return "<0.1%";
  if (pct >= 99.95) return "100%";
  return `${pct.toFixed(1)}%`;
}

export function shortPolicyLabel(policy) {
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
 * Validate regex syntax in `scope` (inline `/.../`) and `rules` (`regex: true` or inline `/.../`).
 */
export function validateRulePatterns(cfgObj) {
  const errs = [];
  if (!cfgObj || typeof cfgObj !== "object") return errs;
  if (Array.isArray(cfgObj.scope)) {
    for (const pat of cfgObj.scope) {
      if (typeof pat !== "string" || !isSlashRegex(pat)) continue;
      try {
        new RegExp(pat.slice(1, -1));
      } catch (exc) {
        errs.push(`Scope: invalid regex ${pat} (${exc.message})`);
      }
    }
  }
  if (!Array.isArray(cfgObj.rules)) return errs;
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

function _scopePrefixMatch(name, prefix) {
  if (!prefix) return true;
  if (prefix.endsWith(".")) return name.startsWith(prefix);
  return name === prefix || name.startsWith(prefix + ".");
}

// ---------------------------------------------------------------------------
// Client-side Plan.resolve + selection.quantizable mirror
// ---------------------------------------------------------------------------
function compilePlan(cfgObj) {
  const scopeRaw = Array.isArray(cfgObj?.scope) ? cfgObj.scope.filter((s) => typeof s === "string") : [];
  const scopeMatchers = scopeRaw.includes("")
    ? []
    : scopeRaw.map((pat) => {
        if (isSlashRegex(pat)) {
          try {
            const re = new RegExp(pat.slice(1, -1));
            return (name) => re.test(name);
          } catch (_) {
            return () => false;
          }
        }
        return (name) => _scopePrefixMatch(name, pat);
      });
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
    const options = (r?.options && typeof r.options === "object") ? r.options : {};
    return {
      idx,
      policy: String(r?.policy || "keep"),
      matchers,
      named,
      options,
    };
  });

  return { scopeMatchers, defPol, rules };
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

function supportsShape(policy, shape, opts) {
  if (!Array.isArray(shape) || shape.length !== 2) return false;
  const k = Number(shape[1]) || 0;
  if (k <= 0) return false;
  const rule = state.schema && state.schema.format_shape_rules && state.schema.format_shape_rules[policy];
  if (!rule) return true;
  if (Array.isArray(rule.k_div)) {
    for (const d of rule.k_div) {
      if (d > 0 && k % d !== 0) return false;
    }
  }
  const o = opts || {};
  if (Array.isArray(rule.k_opt_div)) {
    for (const entry of rule.k_opt_div) {
      if (entry.when) {
        const active = o[entry.when] !== undefined ? Boolean(o[entry.when]) : Boolean(entry.when_default ?? true);
        if (!active) continue;
      }
      const raw = o[entry.key];
      const parsed = raw !== undefined && raw !== null && raw !== "" ? Number(raw) : NaN;
      const d = Number.isFinite(parsed) && parsed > 0 ? parsed : Number(entry.default);
      if (d > 0 && k % d !== 0) return false;
    }
  }
  return true;
}

function resolveLayer(layer, plan) {
  const name = layer.n;
  const wkey = `${name}.weight`;
  const rej = layer.r || null;
  const inScope = !plan.scopeMatchers.length || plan.scopeMatchers.some((fn) => fn(name));
  const inDropScope = inScope || plan.scopeMatchers.some((fn) => fn(wkey));

  // Mirror Plan.is_dropped: named `drop` rules apply even outside scope or on non-2D/small-N weights.
  for (const r of plan.rules) {
    const hit = r.matchers.some((fn) => fn(name) || (r.policy === "drop" && fn(wkey)));
    if (!hit) continue;
    if (r.policy === "drop") {
      if (r.named.length || inDropScope) {
        return { policy: "drop", reason: null, ruleIdx: r.idx };
      }
      continue;
    }
    if (inDropScope || (r.policy === "keep" && r.named.length)) {
      break;
    }
  }

  if (rej === "not-2d") {
    return { policy: "excluded", reason: rej, ruleIdx: -1 };
  }
  if (!inScope) {
    return { policy: "keep", reason: "out-of-scope", ruleIdx: -1 };
  }
  let chosen = null;
  let named = [];
  let chosenOpts = {};
  let ruleIdx = -1;
  for (const r of plan.rules) {
    if (r.matchers.some((fn) => fn(name) || (r.policy === "drop" && fn(wkey)))) {
      chosen = r.policy;
      named = r.named;
      chosenOpts = r.options || {};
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
  // Physical alignment constraint (`qtype.supports_shape`), cannot be overridden by naming.
  if (!supportsShape(chosen, layer.s, chosenOpts)) {
    return { policy: "excluded", reason: "shape", ruleIdx };
  }
  // Structural defaults (`selection.quantizable`)
  if (rej === "not-in-indexed-block" || rej === "small-N") {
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
export function naturalCompare(a, b) {
  const na = /^\d+$/.test(a);
  const nb = /^\d+$/.test(b);
  if (na && nb) return Number(a) - Number(b);
  if (na !== nb) return na ? -1 : 1;
  return a.localeCompare(b);
}

/** Add every ancestor prefix of a dot-separated layer name to *openSet*. */
export function expandPathAncestors(openSet, layerName) {
  const parts = String(layerName || "").split(".");
  let pref = "";
  for (let i = 0; i < parts.length - 1; i++) {
    pref = pref ? `${pref}.${parts[i]}` : parts[i];
    openSet.add(pref);
  }
}

/** Walk a prefix tree in natural order and return the first leaf matching *pred*. */
export function findFirstLeafInTree(tree, pred) {
  const walk = (node) => {
    if (node.leaf && (!pred || pred(node.leaf, node))) return node;
    const kids = [...node.children.values()].sort((a, b) => naturalCompare(a.key, b.key));
    for (const ch of kids) {
      const hit = walk(ch);
      if (hit) return hit;
    }
    return null;
  };
  return walk(tree);
}

/**
 * Build a dot-delimited prefix tree from *items*.
 * Shared across Quantize Layer Tree, Model Compare, and Model Patch views.
 */
export function buildPrefixTree(items, getName, makeLeaf = (item) => item) {
  const root = { key: "", prefix: "", children: new Map(), leaf: null, counts: {} };
  for (const item of items || []) {
    const name = String(getName(item) || "");
    if (!name) continue;
    const parts = name.split(".");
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
    cur.leaf = makeLeaf(item);
  }
  return root;
}

function buildTree(layers, plan, { quantOnly, query }) {
  const q = (query || "").trim().toLowerCase();
  const entries = [];
  for (const layer of layers) {
    const res = resolveLayer(layer, plan);
    if (quantOnly && (layer.r === "not-2d" || (layer.r === "small-N" && res.policy === "excluded"))) continue;
    if (q && !layer.n.toLowerCase().includes(q) && !res.policy.toLowerCase().includes(q)) continue;
    entries.push({ layer, res });
  }
  const root = buildPrefixTree(entries, (e) => e.layer.n);

  function tally(node) {
    const counts = {};
    const weights = {};
    if (node.leaf) {
      const p = node.leaf.res.policy;
      const sz = layerParamCount(node.leaf.layer);
      counts[p] = (counts[p] || 0) + 1;
      weights[p] = (weights[p] || 0) + sz;
    }
    for (const ch of node.children.values()) {
      const sub = tally(ch);
      for (const [k, v] of Object.entries(sub.counts)) {
        counts[k] = (counts[k] || 0) + v;
      }
      for (const [k, v] of Object.entries(sub.weights)) {
        weights[k] = (weights[k] || 0) + v;
      }
    }
    node.counts = counts;
    node.weights = weights;
    return { counts, weights };
  }
  tally(root);
  return root;
}

export function buildNodeTintStyle(
  counts,
  isLeaf,
  { colorFn = policyColor, labelFn = shortPolicyLabel, formatEntry = null } = {}
) {
  // Prefer quantized + keep + error entries over excluded for visual clarity
  const allEntries = Object.entries(counts || {}).filter(([, c]) => c > 0);
  if (!allEntries.length) return { bg: "", stripe: "", breakdown: "" };
  const active = allEntries.filter(([p]) => p !== "excluded" && p !== "absent");
  const shown = active.length ? active : allEntries;
  shown.sort((a, b) => b[1] - a[1]);
  const total = shown.reduce((s, [, c]) => s + c, 0);
  const allTotal = allEntries.reduce((s, [, c]) => s + c, 0);
  const breakdown = allEntries
    .sort((a, b) => b[1] - a[1])
    .map(([p, c]) => (formatEntry ? formatEntry(p, c, allTotal) : `${c} ${labelFn(p)}`))
    .join(" · ");

  if (shown.length === 1) {
    const [pol] = shown[0];
    const col = colorFn(pol);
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
    const col = colorFn(pol);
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
let _seeded = false;
let _seededFirstQuant = "";
let _userCollapsed = false;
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

function _isQuantPolicy(pol) {
  return Boolean(pol && pol !== "keep" && pol !== "drop" && pol !== "excluded" && pol !== "error");
}

function seedDefaultOpenPaths(tree) {
  _openPaths.clear();
  // Open root-level containers (depth 0) and expand directly to the first layer quantized by the config.
  for (const ch of tree.children.values()) {
    if (ch.children.size > 0) _openPaths.add(ch.prefix);
  }
  const firstQuant = findFirstLeafInTree(tree, (leaf) => _isQuantPolicy(leaf?.res?.policy));
  if (firstQuant) {
    expandPathAncestors(_openPaths, firstQuant.prefix);
    _seededFirstQuant = firstQuant.prefix;
  } else {
    _seededFirstQuant = "";
    const firstAny = findFirstLeafInTree(tree, () => true);
    if (firstAny) expandPathAncestors(_openPaths, firstAny.prefix);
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
      _seeded = false;
      _seededFirstQuant = "";
      _userCollapsed = false;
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
    _seeded = false;
    _seededFirstQuant = "";
    _userCollapsed = false;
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

  const firstQuantNode = findFirstLeafInTree(tree, (leaf) => _isQuantPolicy(leaf?.res?.policy));
  const firstQuantKey = firstQuantNode ? firstQuantNode.prefix : "";
  if (!query && (!_seeded || (!_userCollapsed && firstQuantKey && firstQuantKey !== _seededFirstQuant))) {
    seedDefaultOpenPaths(tree);
    _seeded = true;
  }

  const totalShown = Object.values(tree.counts).reduce((s, c) => s + c, 0);
  const totalParams = Object.values(tree.weights || {}).reduce((s, w) => s + w, 0);
  const dropCount = tree.counts.drop || 0;
  const quantCount = Object.entries(tree.counts)
    .filter(([p]) => p !== "keep" && p !== "drop" && p !== "excluded" && p !== "error")
    .reduce((s, [, c]) => s + c, 0);
  const quantParams = Object.entries(tree.weights || {})
    .filter(([p]) => p !== "keep" && p !== "drop" && p !== "excluded" && p !== "error")
    .reduce((s, [, w]) => s + w, 0);
  $("ltSummaryPill").textContent = dropCount
    ? `${quantCount}/${totalShown} quant · ${dropCount} drop`
    : `${quantCount}/${totalShown} quant`;
  $("ltSummaryPill").title =
    `${data.name} (${fmtBytes(data.size_bytes)}) · ${data.weight_count} weight tensors · ` +
    `${fmtPct(quantParams, totalParams)} quantized (${fmtParams(quantParams)}/${fmtParams(totalParams)} params)`;

  const legendEntries = Object.entries(tree.weights || {})
    .filter(([, w]) => w > 0)
    .sort((a, b) => b[1] - a[1]);
  legend.innerHTML = legendEntries
    .map(([pol, w]) => {
      const cnt = tree.counts[pol] || 0;
      const pctStr = fmtPct(w, totalParams);
      const col = policyColor(pol);
      return `<span class="lt-leg-chip" title="${esc(pol)}: ${pctStr} · ${fmtParams(w)} params (${cnt} layer${cnt === 1 ? "" : "s"})">` +
        `<span class="lt-dot" style="background:${col}"></span>` +
        `<span>${esc(shortPolicyLabel(pol))} ${pctStr}</span></span>`;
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
    const nodeParams = Object.values(node.weights || {}).reduce((s, w) => s + w, 0);
    const tint = buildNodeTintStyle(node.weights, !isGroup, {
      formatEntry: (p, w, allTot) =>
        `${fmtPct(w, allTot)} ${shortPolicyLabel(p)} (${fmtParams(w)}, ${node.counts[p] || 0})`,
    });
    const pad = 4 + depth * 12;

    if (isGroup) {
      const isOpen = forceOpen || _openPaths.has(node.prefix);
      const activePols = Object.keys(node.weights || {}).filter((p) => p !== "excluded" && (node.weights[p] || 0) > 0);
      const sizeStr = fmtParams(nodeParams);
      const badgeText = activePols.length === 1
        ? `${shortPolicyLabel(activePols[0])} · ${sizeStr}`
        : (activePols.length > 1 ? `mixed · ${sizeStr}` : sizeStr);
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
        if (node.leaf) emitLeaf(node, depth + 1);
        const sorted = [...node.children.values()].sort((a, b) => naturalCompare(a.key, b.key));
        for (const ch of sorted) emitNode(ch, depth + 1);
      }
    } else if (node.leaf) {
      emitLeaf(node, depth);
    }
  }

  function emitLeaf(node, depth) {
    const pad = 4 + depth * 12;
    const { layer, res } = node.leaf;
    const tint = buildNodeTintStyle({ [res.policy]: 1 }, true);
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
    _userCollapsed = false;
    for (const l of data.layers) {
      expandPathAncestors(_openPaths, l.n);
    }
    renderLayerTree();
  });
  $("ltCollapseBtn").addEventListener("click", () => {
    _openPaths.clear();
    _userCollapsed = true;
    _seeded = true;
    renderLayerTree();
  });
}
