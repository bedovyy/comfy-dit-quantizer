/**
 * Results & Saved Runs workspace:
 * - Saved Runs sidebar (with single & batch delete)
 * - Overview dashboard tables + Copy Markdown summary
 * - Delegates Overview Preview Grid & Visual A/B viewer to `./ab_viewer.js`
 */
import { api } from "../api.js";
import {
  $, copyTextToClipboard, esc, fix, fmtGiB, hooks, isNil, sci, state,
} from "./state.js";
import {
  confirmDeleteRuns, openMarkdownFallbackModal, showErrorModal,
} from "./modals.js";
import {
  initABViewer, openABCompare, setupABViewer, showResultsStage,
} from "./ab_viewer.js";

// ---------------------------------------------------------------------------
// Saved Runs List + Sort + Delete
// ---------------------------------------------------------------------------
const RUN_SORT_KEY = "dq_runs_sort";
const RUN_SORT_MODES = new Set(["newest", "oldest", "name_asc", "name_desc"]);

function runTimestamp(r) {
  if (r && r.created) {
    const t = Date.parse(r.created);
    if (Number.isFinite(t)) return t;
  }
  return (Number(r && r.mtime) || 0) * 1000;
}

function sortedRuns(runs) {
  const mode = ($("runSort") && $("runSort").value) || "newest";
  const cmpName = (a, b) =>
    (a.display_title || a.name).localeCompare(b.display_title || b.name, undefined, {
      numeric: true, sensitivity: "base",
    }) || a.name.localeCompare(b.name);
  return [...runs].sort((a, b) => {
    if (mode === "oldest") return (runTimestamp(a) - runTimestamp(b)) || a.name.localeCompare(b.name);
    if (mode === "name_asc") return cmpName(a, b);
    if (mode === "name_desc") return cmpName(b, a);
    return (runTimestamp(b) - runTimestamp(a)) || b.name.localeCompare(a.name);
  });
}

function updateBatchDeleteBtn() {
  const n = state.checkedRuns.size;
  const btn = $("deleteSelectedRunsBtn");
  btn.classList.toggle("hidden", n === 0);
  btn.textContent = `Delete (${n})`;
}

export async function loadCompareRuns({ clearCache = false } = {}) {
  if (clearCache) state.runCache.clear();
  try {
    state.runs = await api.listCompareRuns();
  } catch (err) {
    state.runs = [];
    showErrorModal({ title: "Failed to load runs", errors: [err.message] });
  }
  const validNames = new Set(state.runs.map((r) => r.name));
  for (const n of [...state.checkedRuns]) {
    if (!validNames.has(n)) state.checkedRuns.delete(n);
  }
  $("badgeResults").textContent = String(state.runs.length);
  updateBatchDeleteBtn();
  renderRunsList();
}

function highlightActiveRunItem() {
  $("runsList").querySelectorAll(".run-item[data-run]").forEach((el) => {
    el.classList.toggle("active", el.dataset.run === state.selectedRun);
  });
}

async function handleDeleteRuns(names) {
  const list = [...new Set(names.filter(Boolean))];
  if (!list.length) return;
  const preview = await api.previewDeleteCompareRuns(list).catch(() => null);
  const { confirmed, deleteOrphans } = await confirmDeleteRuns(list, preview);
  if (!confirmed) return;
  try {
    const res = await api.deleteCompareRuns(list, { deleteOrphans });
    for (const n of res.deleted || []) {
      state.runCache.delete(n);
      state.checkedRuns.delete(n);
    }
    const deletedActive = (res.deleted || []).includes(state.selectedRun);
    await Promise.all([loadCompareRuns(), hooks.refreshCompareCacheBadge()]);
    if (deletedActive) {
      state.selectedRun = null;
      state.selectedResult = null;
      const ordered = sortedRuns(state.runs);
      if (ordered.length) {
        await selectCompareRun(ordered[0].name);
      } else {
        $("resultsContent").classList.add("hidden");
        $("resultsEmpty").classList.remove("hidden");
      }
    }
    if (res.errors && res.errors.length) {
      showErrorModal({ title: "Some runs could not be deleted", errors: res.errors });
    }
  } catch (err) {
    showErrorModal({ title: "Delete run failed", errors: [err.message] });
  }
}

function renderRunsList() {
  const q = ($("runFilter").value || "").trim().toLowerCase();
  const filtered = q
    ? state.runs.filter((r) => {
        const hay = [
          r.name, r.display_title, r.ref_label,
          ...(r.cand_labels || []), ...(r.models || []),
        ].filter(Boolean).join(" ").toLowerCase();
        return hay.includes(q);
      })
    : state.runs;
  const list = sortedRuns(filtered);
  const box = $("runsList");
  if (!list.length) {
    box.innerHTML = `<div class="muted">${state.runs.length ? "No runs match filter." : "No comparison runs yet."}</div>`;
    return;
  }
  box.innerHTML = list.map((r) => {
    const active = r.name === state.selectedRun ? " active" : "";
    const checked = state.checkedRuns.has(r.name) ? " checked" : "";
    const bestSnr = (r.summary || []).reduce((m, s) => (!isNil(s.snr_db) && s.snr_db > m ? s.snr_db : m), -Infinity);
    const bestLp = (r.pixel_summary || []).reduce((m, s) => (!isNil(s.px_lpips) && s.px_lpips < m ? s.px_lpips : m), Infinity);
    const pills = [];
    if (r.has_images) pills.push(`<span class="pill accent">img</span>`);
    if (Number.isFinite(bestLp)) pills.push(`<span class="pill ok">LP ${fix(bestLp, 3)}</span>`);
    if (Number.isFinite(bestSnr)) pills.push(`<span class="pill">SNR ${fix(bestSnr, 1)}</span>`);
    const title = r.display_title || r.name;
    const cands = (r.cand_labels || []).length ? r.cand_labels.join(" · ") : "";
    const createdStr = (r.created || "").replace("T", " ");
    return `<div class="run-item${active}" data-run="${esc(r.name)}" title="${esc(r.name)}">
      <div class="run-head">
        <input type="checkbox" class="run-chk" data-chk-run="${esc(r.name)}"${checked} title="Select for batch delete">
        <div class="run-name">${esc(title)}</div>
        <button class="xs danger run-del-btn" type="button" data-del-run="${esc(r.name)}" title="Delete saved run">×</button>
      </div>
      ${cands ? `<div class="run-cands" title="${esc(cands)}">vs ${esc(cands)}</div>` : ""}
      <div class="run-meta">${esc(createdStr)} · ${r.sample_count || 0}s · ${(r.models || []).length}m</div>
      ${pills.length ? `<div class="pills">${pills.join("")}</div>` : ""}
    </div>`;
  }).join("");
  box.querySelectorAll(".run-chk").forEach((chk) => {
    chk.addEventListener("click", (e) => e.stopPropagation());
    chk.addEventListener("change", () => {
      if (chk.checked) state.checkedRuns.add(chk.dataset.chkRun);
      else state.checkedRuns.delete(chk.dataset.chkRun);
      updateBatchDeleteBtn();
    });
  });
  box.querySelectorAll(".run-del-btn").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      handleDeleteRuns([btn.dataset.delRun]);
    });
  });
  box.querySelectorAll(".run-item").forEach((el) => {
    el.addEventListener("click", () => selectCompareRun(el.dataset.run));
  });
}

export async function selectCompareRun(name) {
  if (!name) return;
  if (name === state.selectedRun && state.selectedResult) {
    if (state.ab.view === "compare") showResultsStage("overview");
    return;
  }
  const seq = ++state.selectRunSeq;
  state.selectedRun = name;
  highlightActiveRunItem();
  $("resultsEmpty").classList.add("hidden");
  $("resultsContent").classList.remove("hidden");

  const applyRun = (res) => {
    if (seq !== state.selectRunSeq) return;
    state.selectedResult = res;
    const summaryRow = state.runs.find((r) => r.name === name);
    $("resTitle").textContent = (summaryRow && summaryRow.display_title) || name;
    $("resTitle").title = name;
    renderResultsDashboard(name, res);
    setupABViewer(name, res);
  };

  if (state.runCache.has(name)) {
    applyRun(state.runCache.get(name));
    return;
  }

  const dimTimer = setTimeout(() => {
    if (seq === state.selectRunSeq) $("resultsContent").classList.add("loading-soft");
  }, 120);
  try {
    const res = await api.getCompareResult(name);
    state.runCache.set(name, res);
    applyRun(res);
  } catch (err) {
    if (seq === state.selectRunSeq) {
      showErrorModal({ title: "Failed to load run result", errors: [err.message] });
    }
  } finally {
    clearTimeout(dimTimer);
    $("resultsContent").classList.remove("loading-soft");
  }
}

// ---------------------------------------------------------------------------
// Statistical Helpers (SE & Paired Head-to-Head)
// ---------------------------------------------------------------------------
function stdErr(values) {
  const fin = values.filter((v) => !isNil(v) && Number.isFinite(Number(v))).map(Number);
  const n = fin.length;
  if (n < 2) return null;
  const mean = fin.reduce((a, b) => a + b, 0) / n;
  const ss = fin.reduce((a, v) => a + (v - mean) * (v - mean), 0);
  return Math.sqrt(ss / ((n - 1) * n));
}

function finalPixelMap(pixelRows) {
  const by = new Map();
  for (const r of pixelRows || []) {
    if (!r || !r.model || !r.sample) continue;
    const key = `${r.model}\0${r.sample}`;
    const prev = by.get(key);
    if (!prev || Number(r.step || 0) >= Number(prev.step || 0)) by.set(key, r);
  }
  return by;
}

function computeClientSeMaps(res) {
  const latSe = new Map();
  const pxLpSe = new Map();
  const pxPsnrSe = new Map();
  const byLat = new Map();
  for (const r of res.final_rows || res.rows || []) {
    if (!r || !r.model) continue;
    if (!byLat.has(r.model)) byLat.set(r.model, []);
    byLat.get(r.model).push(r.snr_db);
  }
  for (const [m, vals] of byLat) {
    const se = stdErr(vals);
    if (se !== null) latSe.set(m, se);
  }
  const byPxLp = new Map();
  const byPxPsnr = new Map();
  for (const r of finalPixelMap(res.pixel_rows).values()) {
    if (!byPxLp.has(r.model)) byPxLp.set(r.model, []);
    if (!byPxPsnr.has(r.model)) byPxPsnr.set(r.model, []);
    byPxLp.get(r.model).push(r.px_lpips);
    byPxPsnr.get(r.model).push(r.px_psnr);
  }
  for (const [m, vals] of byPxLp) {
    const se = stdErr(vals);
    if (se !== null) pxLpSe.set(m, se);
  }
  for (const [m, vals] of byPxPsnr) {
    const se = stdErr(vals);
    if (se !== null) pxPsnrSe.set(m, se);
  }
  return { latSe, pxLpSe, pxPsnrSe };
}

function quantModelNames(res) {
  const ref = res.reference || "orig";
  const out = [];
  const add = (m) => { if (m && m !== ref && !out.includes(m)) out.push(m); };
  for (const r of res.pixel_summary || []) add(r.model);
  for (const r of res.summary || []) add(r.model);
  for (const m of res.models || []) add(typeof m === "string" ? m : m && m.name);
  return out;
}

function computeClientPairwise(res, baseName) {
  const models = quantModelNames(res);
  if (models.length < 2 || !models.includes(baseName)) return [];
  const finalRows = res.final_rows || res.rows || [];
  const pxRows = res.pixel_rows || [];
  if (!finalRows.length && !pxRows.length) {
    const raw = res.pairwise || [];
    return raw.length && raw[0].baseline === baseName ? raw : [];
  }
  const latBy = new Map();
  for (const r of finalRows) {
    if (r && r.model && r.sample) latBy.set(`${r.model}\0${r.sample}`, r);
  }
  const pxBy = finalPixelMap(pxRows);
  const sampleSet = new Set();
  for (const r of finalRows) if (r && r.model === baseName && r.sample) sampleSet.add(r.sample);
  for (const r of pxBy.values()) if (r.model === baseName && r.sample) sampleSet.add(r.sample);
  const samples = [...sampleSet].sort();
  const specs = [
    ["snr_db", true, latBy],
    ["px_lpips", false, pxBy],
    ["px_lpips_patch", false, pxBy],
    ["px_dists", false, pxBy],
    ["px_ms_ssim", true, pxBy],
  ];
  return models.filter((m) => m !== baseName).map((name) => {
    const metrics = {};
    for (const [metric, higherBetter, table] of specs) {
      const deltas = [];
      let nPairs = 0;
      let wins = 0;
      for (const s of samples) {
        const a = table.get(`${baseName}\0${s}`);
        const b = table.get(`${name}\0${s}`);
        if (!a || !b || isNil(a[metric]) || isNil(b[metric])) continue;
        const va = Number(a[metric]);
        const vb = Number(b[metric]);
        if (Number.isNaN(va) || Number.isNaN(vb)) continue;
        nPairs += 1;
        if (higherBetter ? vb > va : vb < va) wins += 1;
        if (Number.isFinite(va) && Number.isFinite(vb)) deltas.push(vb - va);
      }
      if (nPairs) {
        const meanDelta = deltas.length ? deltas.reduce((x, y) => x + y, 0) / deltas.length : 0;
        const seDelta = stdErr(deltas);
        const stat = { wins, n: nPairs, mean_delta: meanDelta };
        if (seDelta !== null) {
          stat.se_delta = seDelta;
          if (seDelta > 1e-15) {
            const t = meanDelta / seDelta;
            if (Number.isFinite(t)) stat.t_stat = t;
          }
        }
        metrics[metric] = stat;
      }
    }
    return { model: name, baseline: baseName, metrics };
  });
}

function renderPairwiseTableHtml(pw) {
  const fmtPair = (m, key, d, higherBetter, unit = "") => {
    const s = m && m[key];
    if (!s) return `<td class="num muted">–</td>`;
    const winRatio = s.n ? s.wins / s.n : 0;
    const hasSe = !isNil(s.se_delta) && Number.isFinite(Number(s.se_delta));
    const hasT = !isNil(s.t_stat) && Number.isFinite(Number(s.t_stat));
    const isBetter = higherBetter ? s.mean_delta > 0 : s.mean_delta < 0;
    let sig = false;
    let cls = "";
    if (hasT) {
      sig = Math.abs(Number(s.t_stat)) >= 2.0;
      if (sig) cls = isBetter ? "best" : "bad";
    } else if (hasSe && Number(s.se_delta) === 0 && s.n >= 2 && s.mean_delta !== 0) {
      sig = true;
      cls = isBetter ? "best" : "bad";
    } else if (!hasSe) {
      cls = winRatio >= 0.65 ? "best" : (winRatio <= 0.35 ? "bad" : "");
    }
    const sign = s.mean_delta >= 0 ? "+" : "";
    const seHtml = hasSe ? `<span class="se-dim">±${fix(s.se_delta, d)}</span>` : "";
    const tipParts = [`paired n=${s.n}`, `Δ=${sign}${fix(s.mean_delta, d)}${unit}`];
    if (hasSe) tipParts.push(`SE=${fix(s.se_delta, d)}${unit}`);
    if (hasT) tipParts.push(`t=${Number(s.t_stat) >= 0 ? "+" : ""}${fix(s.t_stat, 2)}${sig ? " (|t|≥2)" : " (noise)"}`);
    return `<td class="num ${cls}" data-sort="${winRatio}" title="${esc(tipParts.join(" · "))}">${s.wins}/${s.n} (${sign}${fix(s.mean_delta, d)}${seHtml}${unit}${sig ? "*" : ""})</td>`;
  };
  let html = `<table class="tbl"><thead><tr>` +
    `<th class="sortable" data-sort-type="str" data-sort-def="asc">model</th>` +
    `<th class="sortable" data-sort-type="num" data-sort-def="desc">snr</th>` +
    `<th class="sortable" data-sort-type="num" data-sort-def="desc">lpips</th>` +
    `<th class="sortable" data-sort-type="num" data-sort-def="desc">patch_lp</th>` +
    `<th class="sortable" data-sort-type="num" data-sort-def="desc">dists</th>` +
    `<th class="sortable" data-sort-type="num" data-sort-def="desc">ms_ssim</th>` +
    `</tr></thead><tbody>`;
  for (const item of pw) {
    const m = item.metrics || {};
    html += `<tr><td class="model-col" data-sort="${esc(item.model)}" title="${esc(item.model)}"><strong>${esc(item.model)}</strong></td>` +
      fmtPair(m, "snr_db", 2, true, " dB") +
      fmtPair(m, "px_lpips", 4, false) +
      fmtPair(m, "px_lpips_patch", 4, false) +
      fmtPair(m, "px_dists", 4, false) +
      fmtPair(m, "px_ms_ssim", 4, true) + `</tr>`;
  }
  html += `</tbody></table>`;
  return html;
}

// ---------------------------------------------------------------------------
// Markdown Summary Export
// ---------------------------------------------------------------------------
function resolveDomainSummaries(res) {
  if (Array.isArray(res.domain_summary) && res.domain_summary.length >= 2) {
    return res.domain_summary;
  }
  const samples = Array.isArray(res.samples) ? res.samples : [];
  if (!samples.length) return [];
  const srcOrder = [];
  const srcSamples = new Map();
  for (const s of samples) {
    if (!s || !s.name) continue;
    let src = String(s.source || "").trim();
    if (!src && String(s.name).includes("/")) {
      src = String(s.name).split("/", 1)[0];
    }
    if (!src) continue;
    if (!srcSamples.has(src)) {
      srcOrder.push(src);
      srcSamples.set(src, new Set());
    }
    srcSamples.get(src).add(s.name);
  }
  if (srcOrder.length < 2) return [];

  const finalRows = res.final_rows || res.rows || [];
  const pxRows = res.pixel_rows || [];
  const models = [];
  for (const r of (res.summary || res.pixel_summary || [])) {
    if (r && r.model && !models.includes(r.model)) models.push(r.model);
  }
  if (!models.length) {
    for (const r of finalRows) {
      if (r && r.model && !models.includes(r.model)) models.push(r.model);
    }
  }
  const meanOf = (arr, k) => {
    const vals = arr.map((r) => r[k]).filter((v) => !isNil(v) && Number.isFinite(Number(v)));
    return vals.length ? vals.reduce((a, b) => a + Number(b), 0) / vals.length : null;
  };
  return srcOrder.map((src) => {
    const snames = srcSamples.get(src);
    const dFin = finalRows.filter((r) => snames.has(r.sample));
    const dPx = pxRows.filter((r) => snames.has(r.sample));
    const summary = models.map((m) => {
      const mine = dFin.filter((r) => r.model === m);
      return mine.length ? {
        model: m,
        snr_db: meanOf(mine, "snr_db"),
        cos: meanOf(mine, "cos"),
        var_ratio: meanOf(mine, "var_ratio"),
        rel_rmse: meanOf(mine, "rel_rmse"),
      } : null;
    }).filter(Boolean);
    const pixel_summary = dPx.length ? models.map((m) => {
      const mine = dPx.filter((r) => r.model === m);
      return mine.length ? {
        model: m,
        px_psnr: meanOf(mine, "px_psnr"),
        px_ms_ssim: meanOf(mine, "px_ms_ssim"),
        px_lpips: meanOf(mine, "px_lpips"),
        px_dists: meanOf(mine, "px_dists"),
        px_lpips_patch: meanOf(mine, "px_lpips_patch"),
      } : null;
    }).filter(Boolean) : [];
    return { source: src, n_samples: snames.size, summary, pixel_summary };
  });
}

function buildRunMarkdown(name, res) {
  const secMap = res.sampling_sec_per_img || {};
  const timingMap = res.timing || {};
  const sizeMap = {};
  for (const m of res.models || []) {
    if (m && typeof m === "object" && m.name && m.size_bytes) sizeMap[m.name] = m.size_bytes;
  }
  const refName = res.reference || "orig";
  const refSec = (timingMap[refName] && timingMap[refName].steady_mean_sec) || secMap[refName];
  const refBytes = sizeMap[refName];
  const hasSpeed = Object.keys(secMap).length > 0 || Object.keys(timingMap).length > 0;
  const hasSize = Object.keys(sizeMap).length > 0;

  const fmtSpeed = (m) => {
    const t = timingMap[m];
    const sec = (t && !isNil(t.steady_mean_sec)) ? t.steady_mean_sec : secMap[m];
    if (isNil(sec)) return "–";
    const spd = refSec && sec > 0 ? ` (${fix(refSec / sec, 2)}×)` : "";
    return `${fix(sec, 2)}s${spd}`;
  };
  const fmtSize = (m) => {
    const b = sizeMap[m];
    if (!b) return "–";
    const pct = refBytes ? ` (${Math.round((100 * b) / refBytes)}%)` : "";
    return `${fmtGiB(b)}${pct}`;
  };

  const lines = [`### ${name}`, ""];
  const meta = [`ref: \`${refName}\``, `${(res.samples || []).length} samples`];
  if (refSec) meta.push(`ref speed: ${fix(refSec, 2)} s/img`);
  if (refBytes) meta.push(`ref size: ${fmtGiB(refBytes)}`);
  if (res.created) meta.push(res.created);
  lines.push(meta.join(" · "), "");

  const seMaps = computeClientSeMaps(res);
  const pxSum = res.pixel_summary || [];
  if (pxSum.length) {
    const cols = [
      ["px_psnr", "PSNR ↑", 2],
      ["px_ms_ssim", "MS-SSIM ↑", 4],
      ["px_lpips", "LPIPS ↓", 4],
      ["px_dists", "DISTS ↓", 4],
      ["px_lpips_patch", "Patch LP ↓", 4],
      ["px_lpips_max", "LPIPS max ↓", 4],
      ["px_temp_psnr", "tPSNR ↑", 2],
      ["px_temp_err", "tErr ↓", 4],
      ["aud_snr_db", "Aud SNR ↑", 2],
      ["aud_stft_l1", "Aud STFT ↓", 4],
    ].filter(([k]) => pxSum.some((r) => !isNil(r[k])));
    const hdr = ["Model", ...cols.map(([, l]) => l), ...(hasSpeed ? ["Speed"] : []), ...(hasSize ? ["Size"] : [])];
    lines.push("#### Pixel Perceptual Quality (final step)", "");
    lines.push("| " + hdr.join(" | ") + " |");
    lines.push("| " + hdr.map((_, i) => (i === 0 ? "---" : "---:")).join(" | ") + " |");
    for (const r of pxSum) {
      const cells = [
        `\`${r.model}\``,
        ...cols.map(([k, , d]) => {
          const baseVal = fix(r[k], d);
          if (k === "px_lpips") {
            const se = !isNil(r.px_lpips_se) ? r.px_lpips_se : seMaps.pxLpSe.get(r.model);
            if (!isNil(se)) return `${baseVal} ±${fix(se, d)}`;
          }
          return baseVal;
        }),
        ...(hasSpeed ? [fmtSpeed(r.model)] : []),
        ...(hasSize ? [fmtSize(r.model)] : []),
      ];
      lines.push("| " + cells.join(" | ") + " |");
    }
    lines.push("");
  }

  const sum = res.summary || [];
  if (sum.length) {
    const cols = [
      ["snr_db", "SNR dB ↑", (v) => fix(v, 2)],
      ["snr_p10", "SNR p10 ↑", (v) => fix(v, 2)],
      ["snr_min", "SNR min ↑", (v) => fix(v, 2)],
      ["audio_snr_db", "Aud Lat SNR ↑", (v) => fix(v, 2)],
      ["cos", "Cos ↑", (v) => fix(v, 5)],
      ["var_ratio", "VarRatio", (v) => fix(v, 3)],
      ["rel_rmse", "RelRMSE ↓", sci],
    ].filter(([k]) => sum.some((r) => !isNil(r[k])));
    const hdr = ["Model", ...cols.map(([, l]) => l), ...(hasSpeed ? ["Speed"] : []), ...(hasSize ? ["Size"] : [])];
    lines.push("#### Latent Fidelity (final step)", "");
    lines.push("| " + hdr.join(" | ") + " |");
    lines.push("| " + hdr.map((_, i) => (i === 0 ? "---" : "---:")).join(" | ") + " |");
    for (const r of sum) {
      const cells = [
        `\`${r.model}\``,
        ...cols.map(([k, , f]) => {
          const baseVal = f(r[k]);
          if (k === "snr_db") {
            const se = !isNil(r.snr_se) ? r.snr_se : seMaps.latSe.get(r.model);
            if (!isNil(se)) return `${baseVal} ±${fix(se, 2)}`;
          }
          return baseVal;
        }),
        ...(hasSpeed ? [fmtSpeed(r.model)] : []),
        ...(hasSize ? [fmtSize(r.model)] : []),
      ];
      lines.push("| " + cells.join(" | ") + " |");
    }
    lines.push("");
  }

  const domains = resolveDomainSummaries(res);
  if (domains.length >= 2) {
    const hasPx = domains.some((d) => Array.isArray(d.pixel_summary) && d.pixel_summary.length);
    const dCols = hasPx
      ? [
          ["px_psnr", "PSNR ↑", 2],
          ["px_ms_ssim", "MS-SSIM ↑", 4],
          ["px_lpips", "LPIPS ↓", 4],
          ["px_dists", "DISTS ↓", 4],
          ["px_lpips_patch", "Patch LP ↓", 4],
          ["snr_db", "SNR dB ↑", 2],
        ]
      : [
          ["snr_db", "SNR dB ↑", 2],
          ["snr_p10", "SNR p10 ↑", 2],
          ["cos", "Cos ↑", 5],
        ];
    lines.push("#### Per-Domain Breakdown", "");
    const hdr = ["Domain", "Model", ...dCols.map(([, l]) => l)];
    lines.push("| " + hdr.join(" | ") + " |");
    lines.push("| " + hdr.map((_, i) => (i <= 1 ? "---" : "---:")).join(" | ") + " |");
    for (const d of domains) {
      const latByM = new Map((d.summary || []).map((r) => [r.model, r]));
      const pxByM = new Map((d.pixel_summary || []).map((r) => [r.model, r]));
      const mList = [...new Set([...pxByM.keys(), ...latByM.keys()])];
      for (const m of mList) {
        const merged = { ...(latByM.get(m) || {}), ...(pxByM.get(m) || {}) };
        const cells = [
          `${d.source} (${d.n_samples})`,
          `\`${m}\``,
          ...dCols.map(([k, , dec]) => fix(merged[k], dec)),
        ];
        lines.push("| " + cells.join(" | ") + " |");
      }
    }
    lines.push("");
  }
  return lines.join("\n").trim() + "\n";
}

// ---------------------------------------------------------------------------
// Results Dashboard Tables (with click-header sorting)
// ---------------------------------------------------------------------------
function bindSortableTables(root) {
  root.querySelectorAll("table.tbl").forEach((tbl) => {
    const ths = [...tbl.querySelectorAll("thead th.sortable")];
    const tbody = tbl.querySelector("tbody");
    if (!ths.length || !tbody) return;
    ths.forEach((th, colIdx) => {
      th.addEventListener("click", () => {
        const curDir = th.dataset.sortDir || "";
        const nextDir = curDir ? (curDir === "asc" ? "desc" : "asc") : (th.dataset.sortDef || "asc");
        ths.forEach((o) => {
          delete o.dataset.sortDir;
          o.classList.remove("sort-asc", "sort-desc");
        });
        th.dataset.sortDir = nextDir;
        th.classList.add(nextDir === "asc" ? "sort-asc" : "sort-desc");

        const isNum = th.dataset.sortType === "num";
        const mul = nextDir === "asc" ? 1 : -1;
        const rows = [...tbody.querySelectorAll("tr")];
        rows.sort((ra, rb) => {
          const ca = ra.children[colIdx];
          const cb = rb.children[colIdx];
          const va = ca ? ca.dataset.sort : undefined;
          const vb = cb ? cb.dataset.sort : undefined;
          const ma = va === undefined || va === "";
          const mb = vb === undefined || vb === "";
          if (ma && mb) return 0;
          if (ma) return 1; // keep missing values at the bottom
          if (mb) return -1;
          if (isNum) {
            const na = Number(va);
            const nb = Number(vb);
            if (!Number.isFinite(na) && !Number.isFinite(nb)) return 0;
            if (!Number.isFinite(na)) return 1;
            if (!Number.isFinite(nb)) return -1;
            return (na - nb) * mul;
          }
          return va.localeCompare(vb, undefined, { numeric: true, sensitivity: "base" }) * mul;
        });
        for (const r of rows) tbody.appendChild(r);
      });
    });
  });
}

function renderResultsDashboard(name, res) {
  const secMap = res.sampling_sec_per_img || {};
  const timingMap = res.timing || {};
  const sizeMap = {};
  for (const m of res.models || []) {
    if (m && typeof m === "object" && m.name && m.size_bytes) sizeMap[m.name] = m.size_bytes;
  }
  const refName = res.reference || "";
  const refSec = (timingMap[refName] && timingMap[refName].steady_mean_sec) || secMap[refName];
  const refIts = timingMap[refName] && timingMap[refName].steady_it_per_sec;
  const refBytes = sizeMap[refName];

  const domains = resolveDomainSummaries(res);
  const pills = [
    `<span class="pill accent">ref: ${esc(refName || "?")}</span>`,
    `<span class="pill">${(res.samples || []).length} samples</span>`,
  ];
  if (domains.length >= 2) {
    pills.push(`<span class="pill cyan" title="${esc(domains.map((d) => `${d.source} (${d.n_samples})`).join(", "))}">${domains.length} domains</span>`);
  }
  if (res.attention && !["default", "sdpa", "pytorch"].includes(res.attention)) {
    pills.push(`<span class="pill cyan" title="ComfyUI attention backend used during sampling">attn: ${esc(res.attention)}</span>`);
  }
  if (res.videos && Object.keys(res.videos).length) {
    let sampleVid = null;
    for (const byS of Object.values(res.videos)) {
      const first = Object.values(byS || {})[0];
      if (first) { sampleVid = first; break; }
    }
    if (sampleVid) {
      const vParts = [`video`];
      if (sampleVid.frames) vParts.push(`${sampleVid.frames}f`);
      if (sampleVid.fps) vParts.push(`${sampleVid.fps}fps`);
      if (sampleVid.has_audio) vParts.push("audio");
      pills.push(`<span class="pill ok">${esc(vParts.join(" · "))}</span>`);
    }
  }
  if (res.created) pills.push(`<span class="pill">${esc(res.created)}</span>`);
  if (refSec) {
    const itsStr = refIts ? ` · ${fix(refIts, 1)} it/s` : "";
    pills.push(`<span class="pill cyan" title="Steady-state speed excluding 1st warmup sample (includes latent capture)">ref ${fix(refSec, 2)} s/img${itsStr}</span>`);
  }
  if (refBytes) pills.push(`<span class="pill">ref ${fmtGiB(refBytes)}</span>`);
  $("resMetaPills").innerHTML = pills.join("");

  const hasSpeed = Object.keys(secMap).length > 0 || Object.keys(timingMap).length > 0;
  const hasSize = Object.keys(sizeMap).length > 0;
  const speedCell = (modelName) => {
    const t = timingMap[modelName];
    const sec = (t && !isNil(t.steady_mean_sec)) ? t.steady_mean_sec : secMap[modelName];
    if (isNil(sec)) return `<td class="num muted">–</td>`;
    const spd = refSec && sec > 0 ? refSec / sec : null;
    const spdStr = spd !== null ? ` (${fix(spd, 2)}×)` : "";
    const tip = t
      ? `steady ${fix(t.steady_mean_sec, 2)}s (median ${fix(t.steady_median_sec, 2)}s, ${fix(t.steady_it_per_sec, 2)} it/s; warmup ${fix(t.warmup_sec, 2)}s; includes latent capture)`
      : "mean s/img (includes latent capture)";
    const cls = spd !== null && spd >= 1.15 ? " best" : (spd !== null && spd < 0.9 ? " bad" : "");
    return `<td class="num${cls}" data-sort="${Number(sec)}" title="${esc(tip)}">${fix(sec, 2)}s${spdStr}</td>`;
  };
  const sizeCell = (modelName) => {
    const b = sizeMap[modelName];
    if (!b) return `<td class="num muted">–</td>`;
    const pct = refBytes ? ` (${Math.round((100 * b) / refBytes)}%)` : "";
    return `<td class="num" data-sort="${Number(b)}">${fmtGiB(b)}${pct}</td>`;
  };

  const seMaps = computeClientSeMaps(res);
  let h = "";

  const pxSum = res.pixel_summary || [];
  if (pxSum.length) {
    const pxCols = [
      { k: "px_psnr", lbl: "psnr ↑", d: 2, hi: true },
      { k: "px_ms_ssim", lbl: "ms_ssim ↑", d: 4, hi: true },
      { k: "px_lpips", lbl: "lpips ↓", d: 4, hi: false },
      { k: "px_dists", lbl: "dists ↓", d: 4, hi: false },
      { k: "px_lpips_patch", lbl: "patch_lp ↓", d: 4, hi: false },
      { k: "px_lpips_max", lbl: "lpips_max ↓", d: 4, hi: false },
      { k: "px_dists_max", lbl: "dists_max ↓", d: 4, hi: false },
      { k: "px_ms_ssim_min", lbl: "ms_min ↑", d: 4, hi: true },
      { k: "px_temp_psnr", lbl: "t_psnr ↑", d: 2, hi: true, tip: "Temporal frame-diff PSNR (higher = less flicker / motion drift)" },
      { k: "px_temp_err", lbl: "t_err ↓", d: 4, hi: false, tip: "Temporal frame-diff MAE (lower = steadier motion)" },
      { k: "aud_snr_db", lbl: "aud_snr ↑", d: 2, hi: true, tip: "Decoded audio waveform SNR (dB)" },
      { k: "aud_stft_l1", lbl: "aud_stft ↓", d: 4, hi: false, tip: "Multi-resolution log-STFT spectral L1 distance (lower = closer timbre/speech)" },
      { k: "aud_cos", lbl: "aud_cos ↑", d: 4, hi: true, tip: "Log-STFT spectral cosine similarity" },
    ].filter((c) => pxSum.some((r) => !isNil(r[c.k])));

    const best = {};
    for (const c of pxCols) {
      const vals = pxSum.map((r) => r[c.k]).filter((v) => !isNil(v));
      if (vals.length > 1) best[c.k] = c.hi ? Math.max(...vals) : Math.min(...vals);
    }

    h += `<div class="section-title"><span>1 · Pixel Perceptual Quality (final step)</span><span class="hint">green = best · click header to sort · speed = steady excl. 1st</span></div>`;
    h += `<div class="tbl-wrap"><table class="tbl"><thead><tr><th class="sortable" data-sort-type="str" data-sort-def="asc">model</th>` +
      pxCols.map((c) => `<th class="sortable" data-sort-type="num" data-sort-def="${c.hi ? "desc" : "asc"}"${c.tip ? ` title="${esc(c.tip)}"` : ""}>${c.lbl}</th>`).join("") +
      (hasSpeed ? `<th class="sortable" data-sort-type="num" data-sort-def="asc" title="Steady-state s/img (excl. 1st warmup sample, includes latent capture)">speed</th>` : "") +
      (hasSize ? `<th class="sortable" data-sort-type="num" data-sort-def="asc">size</th>` : "") +
      `</tr></thead><tbody>`;
    for (const row of pxSum) {
      h += `<tr class="click" data-pick-b="${esc(row.model)}"><td class="model-col" data-sort="${esc(row.model)}" title="${esc(row.model)}"><strong>${esc(row.model)}</strong></td>`;
      for (const c of pxCols) {
        const v = row[c.k];
        let cls = "num";
        if (!isNil(v) && best[c.k] !== undefined && Math.abs(v - best[c.k]) < 1e-9) cls += " best";
        else if (c.k === "px_lpips_patch" && !isNil(v) && v >= 0.45) cls += " bad";
        const ds = isNil(v) ? "" : ` data-sort="${Number(v)}"`;
        let cellHtml = fix(v, c.d);
        let tipAttr = "";
        if (c.k === "px_lpips" && !isNil(v)) {
          const se = !isNil(row.px_lpips_se) ? row.px_lpips_se : seMaps.pxLpSe.get(row.model);
          if (!isNil(se)) {
            cellHtml += `<span class="se-dim">±${fix(se, c.d)}</span>`;
            tipAttr = ` title="mean ${fix(v, c.d)} ± ${fix(se, c.d)} (SE)"`;
          }
        } else if (c.k === "px_psnr" && !isNil(v)) {
          const se = !isNil(row.px_psnr_se) ? row.px_psnr_se : seMaps.pxPsnrSe.get(row.model);
          if (!isNil(se)) tipAttr = ` title="mean ${fix(v, c.d)} ± ${fix(se, c.d)} dB (SE)"`;
        }
        h += `<td class="${cls}"${ds}${tipAttr}>${cellHtml}</td>`;
      }
      if (hasSpeed) h += speedCell(row.model);
      if (hasSize) h += sizeCell(row.model);
      h += `</tr>`;
    }
    h += `</tbody></table></div>`;
  }

  const qModels = quantModelNames(res);
  const defaultPwBase = (res.pairwise && res.pairwise.length && res.pairwise[0].baseline) || qModels[0] || "";
  const pw = qModels.length >= 2 ? computeClientPairwise(res, defaultPwBase) : (res.pairwise || []);
  if (pw.length) {
    const baseOpts = qModels.map((m) => `<option value="${esc(m)}"${m === defaultPwBase ? " selected" : ""}>${esc(m)}</option>`).join("");
    const baseCtrl = qModels.length >= 2
      ? `<select id="pwBaseSelect" class="pw-base-select" title="Baseline model for paired head-to-head comparison">${baseOpts}</select>`
      : esc(defaultPwBase || "baseline");
    h += `<div class="section-title"><span class="section-title-left"><span>2 · Paired Head-to-Head vs</span>${baseCtrl}</span><span class="hint">wins/n (Δ±SE · * |t|≥2)</span></div>`;
    h += `<div id="pwTableWrap" class="tbl-wrap">${renderPairwiseTableHtml(pw)}</div>`;
  }

  const sum = res.summary || [];
  if (sum.length) {
    const latCols = [
      { k: "snr_db", lbl: "snr_db ↑", fmt: (v) => fix(v, 2), hi: true },
      { k: "snr_p10", lbl: "snr_p10 ↑", fmt: (v) => fix(v, 2), hi: true },
      { k: "snr_min", lbl: "snr_min ↑", fmt: (v) => fix(v, 2), hi: true },
      { k: "audio_snr_db", lbl: "aud_lat_snr ↑", fmt: (v) => fix(v, 2), hi: true },
      { k: "cos", lbl: "cos ↑", fmt: (v) => fix(v, 5), hi: true },
      { k: "var_ratio", lbl: "var_ratio →1", fmt: (v) => fix(v, 3), hi: null },
      { k: "rel_rmse", lbl: "rel_rmse ↓", fmt: sci, hi: false },
    ].filter((c) => sum.some((r) => !isNil(r[c.k])));

    h += `<div class="section-title"><span>3 · Latent Fidelity (final step)</span></div>`;
    h += `<div class="tbl-wrap"><table class="tbl"><thead><tr><th class="sortable" data-sort-type="str" data-sort-def="asc">model</th>` +
      latCols.map((c) => `<th class="sortable" data-sort-type="num" data-sort-def="${c.hi === true ? "desc" : "asc"}">${c.lbl}</th>`).join("") +
      (hasSpeed ? `<th class="sortable" data-sort-type="num" data-sort-def="asc">speed</th>` : "") +
      (hasSize ? `<th class="sortable" data-sort-type="num" data-sort-def="asc">size</th>` : "") + `</tr></thead><tbody>`;
    for (const row of sum) {
      h += `<tr class="click" data-pick-b="${esc(row.model)}"><td class="model-col" data-sort="${esc(row.model)}" title="${esc(row.model)}"><strong>${esc(row.model)}</strong></td>`;
      for (const c of latCols) {
        const v = row[c.k];
        let cls = "num";
        if (c.k === "var_ratio" && !isNil(v) && Math.abs(v - 1.0) > 0.03) cls += " bad";
        const sortVal = isNil(v) ? "" : (c.k === "var_ratio" ? Math.abs(Number(v) - 1.0) : Number(v));
        const ds = sortVal === "" ? "" : ` data-sort="${sortVal}"`;
        let cellHtml = c.fmt(v);
        let tipAttr = "";
        if (c.k === "snr_db" && !isNil(v)) {
          const se = !isNil(row.snr_se) ? row.snr_se : seMaps.latSe.get(row.model);
          if (!isNil(se)) {
            cellHtml += `<span class="se-dim">±${fix(se, 2)}</span>`;
            tipAttr = ` title="mean ${fix(v, 2)} ± ${fix(se, 2)} dB (SE)"`;
          }
        }
        h += `<td class="${cls}"${ds}${tipAttr}>${cellHtml}</td>`;
      }
      if (hasSpeed) h += speedCell(row.model);
      if (hasSize) h += sizeCell(row.model);
      h += `</tr>`;
    }
    h += `</tbody></table></div>`;
  }

  if (domains.length >= 2) {
    const allMerged = [];
    for (const d of domains) {
      const latByM = new Map((d.summary || []).map((r) => [r.model, r]));
      const pxByM = new Map((d.pixel_summary || []).map((r) => [r.model, r]));
      const mList = [...new Set([...pxByM.keys(), ...latByM.keys()])];
      for (const m of mList) {
        allMerged.push({ _domain: d.source, model: m, ...(latByM.get(m) || {}), ...(pxByM.get(m) || {}) });
      }
    }
    const domCols = [
      { k: "px_psnr", lbl: "psnr ↑", d: 2, hi: true },
      { k: "px_ms_ssim", lbl: "ms_ssim ↑", d: 4, hi: true },
      { k: "px_lpips", lbl: "lpips ↓", d: 4, hi: false },
      { k: "px_dists", lbl: "dists ↓", d: 4, hi: false },
      { k: "px_lpips_patch", lbl: "patch_lp ↓", d: 4, hi: false },
      { k: "snr_db", lbl: "snr_db ↑", d: 2, hi: true },
      { k: "snr_p10", lbl: "snr_p10 ↑", d: 2, hi: true },
      { k: "cos", lbl: "cos ↑", d: 5, hi: true },
    ].filter((c) => allMerged.some((r) => !isNil(r[c.k])));

    if (domCols.length) {
      const nCols = 1 + domCols.length;
      h += `<div class="section-title"><span>4 · Per-Domain Breakdown (${domains.length} sets)</span><span class="hint">green = best within each domain</span></div>`;
      h += `<div class="tbl-wrap"><table class="tbl"><thead><tr><th>model</th>` +
        domCols.map((c) => `<th>${c.lbl}</th>`).join("") +
        `</tr></thead><tbody>`;
      for (const d of domains) {
        const latByM = new Map((d.summary || []).map((r) => [r.model, r]));
        const pxByM = new Map((d.pixel_summary || []).map((r) => [r.model, r]));
        const mList = [...new Set([...pxByM.keys(), ...latByM.keys()])];
        const rowsForDom = mList.map((m) => ({ model: m, ...(latByM.get(m) || {}), ...(pxByM.get(m) || {}) }));
        const bestD = {};
        for (const c of domCols) {
          const vals = rowsForDom.map((r) => r[c.k]).filter((v) => !isNil(v));
          if (vals.length > 1) bestD[c.k] = c.hi ? Math.max(...vals) : Math.min(...vals);
        }
        h += `<tr class="domain-group-row"><td colspan="${nCols}">${esc(d.source)} <span class="hint">(${d.n_samples} sample${d.n_samples === 1 ? "" : "s"})</span></td></tr>`;
        for (const r of rowsForDom) {
          h += `<tr class="click" data-pick-b="${esc(r.model)}"><td class="model-col" title="${esc(r.model)}"><strong>${esc(r.model)}</strong></td>`;
          for (const c of domCols) {
            const v = r[c.k];
            let cls = "num";
            if (!isNil(v) && bestD[c.k] !== undefined && Math.abs(v - bestD[c.k]) < 1e-9) cls += " best";
            else if (c.k === "px_lpips_patch" && !isNil(v) && v >= 0.45) cls += " bad";
            h += `<td class="${cls}">${fix(v, c.d)}</td>`;
          }
          h += `</tr>`;
        }
      }
      h += `</tbody></table></div>`;
    }
  }

  const finalRows = res.final_rows || res.rows || [];
  const pxRows = res.pixel_rows || [];
  const hasPerSampleSec = Object.values(timingMap).some((t) => t && t.per_sample && Object.keys(t.per_sample).length);
  if (finalRows.length || pxRows.length) {
    const byKey = new Map();
    for (const r of finalRows) byKey.set(`${r.model}\0${r.sample}`, { ...r });
    for (const r of pxRows) {
      const key = `${r.model}\0${r.sample}`;
      const cur = byKey.get(key) || { model: r.model, sample: r.sample };
      if (cur._pxStep === undefined || Number(r.step) >= cur._pxStep) {
        byKey.set(key, { ...cur, ...r, _pxStep: Number(r.step) });
      }
    }
    const merged = [...byKey.values()].sort((a, b) =>
      (Number(b.px_lpips_patch ?? b.px_lpips ?? -1) - Number(a.px_lpips_patch ?? a.px_lpips ?? -1)) ||
      (Number(a.snr_db ?? 99) - Number(b.snr_db ?? 99))
    );
    const numAttr = (v) => (isNil(v) ? "" : ` data-sort="${Number(v)}"`);
    h += `<details class="drawer mt-md"><summary>Per-sample metrics (${merged.length} rows — click a row to inspect in A/B viewer)</summary><div class="drawer-body tbl-wrap">`;
    h += `<table class="tbl"><thead><tr>` +
      `<th class="sortable" data-sort-type="str" data-sort-def="asc">model</th>` +
      `<th class="sortable" data-sort-type="str" data-sort-def="asc">sample</th>` +
      `<th class="sortable" data-sort-type="num" data-sort-def="desc">snr</th>` +
      `<th class="sortable" data-sort-type="num" data-sort-def="asc">lpips</th>` +
      `<th class="sortable" data-sort-type="num" data-sort-def="asc">patch_lp</th>` +
      `<th class="sortable" data-sort-type="num" data-sort-def="asc">dists</th>` +
      `<th class="sortable" data-sort-type="num" data-sort-def="desc">ms_ssim</th>` +
      `<th class="sortable" data-sort-type="num" data-sort-def="desc">psnr</th>` +
      (hasPerSampleSec ? `<th class="sortable" data-sort-type="num" data-sort-def="asc">sec</th>` : "") + `</tr></thead><tbody>`;
    for (const r of merged) {
      let secTd = "";
      if (hasPerSampleSec) {
        const mt = timingMap[r.model];
        const sv = mt && mt.per_sample ? mt.per_sample[r.sample] : null;
        const isWu = mt && mt.warmup_sample === r.sample && (mt.n_samples || 0) >= 2;
        secTd = `<td class="num${isWu ? " muted" : ""}"${numAttr(sv)}${isWu ? ' title="1st sample (includes warmup)"' : ""}>${isNil(sv) ? "–" : fix(sv, 2) + "s" + (isWu ? " *" : "")}</td>`;
      }
      h += `<tr class="click" data-jump-model="${esc(r.model)}" data-jump-sample="${esc(r.sample)}">
        <td data-sort="${esc(r.model)}">${esc(r.model)}</td><td data-sort="${esc(r.sample)}">${esc(r.sample)}</td>
        <td class="num"${numAttr(r.snr_db)}>${fix(r.snr_db, 2)}</td>
        <td class="num"${numAttr(r.px_lpips)}>${fix(r.px_lpips, 4)}</td>
        <td class="num${!isNil(r.px_lpips_patch) && r.px_lpips_patch >= 0.45 ? " bad" : ""}"${numAttr(r.px_lpips_patch)}>${fix(r.px_lpips_patch, 4)}</td>
        <td class="num"${numAttr(r.px_dists)}>${fix(r.px_dists, 4)}</td>
        <td class="num"${numAttr(r.px_ms_ssim)}>${fix(r.px_ms_ssim, 4)}</td>
        <td class="num"${numAttr(r.px_psnr)}>${fix(r.px_psnr, 2)}</td>
        ${secTd}
      </tr>`;
    }
    h += `</tbody></table></div></details>`;
  }

  $("resTablesCard").innerHTML = h || `<div class="muted">No metric tables found in result JSON.</div>`;
  bindSortableTables($("resTablesCard"));

  const pwSel = $("pwBaseSelect");
  if (pwSel) {
    pwSel.addEventListener("change", () => {
      const wrap = $("pwTableWrap");
      if (!wrap) return;
      wrap.innerHTML = renderPairwiseTableHtml(computeClientPairwise(res, pwSel.value));
      bindSortableTables(wrap);
    });
  }

  $("resTablesCard").querySelectorAll("tr[data-pick-b]").forEach((tr) => {
    tr.addEventListener("click", () => {
      const m = tr.dataset.pickB;
      if ([...$("abModelB").options].some((o) => o.value === m)) {
        $("abModelB").value = m;
        state.ab.modelB = m;
      }
      if ($("abSample").options.length > 0) {
        openABCompare(state.ab.sample || $("abSample").value || null, m);
      }
    });
  });
  $("resTablesCard").querySelectorAll("tr[data-jump-sample]").forEach((tr) => {
    tr.addEventListener("click", () => {
      openABCompare(tr.dataset.jumpSample, tr.dataset.jumpModel);
    });
  });
}


// ---------------------------------------------------------------------------
// Event Wiring
// ---------------------------------------------------------------------------
export function initResults() {
  try {
    const saved = localStorage.getItem(RUN_SORT_KEY);
    if (saved && RUN_SORT_MODES.has(saved)) $("runSort").value = saved;
  } catch (_) {}
  $("runSort").addEventListener("change", () => {
    try { localStorage.setItem(RUN_SORT_KEY, $("runSort").value); } catch (_) {}
    renderRunsList();
  });
  $("refreshRuns").addEventListener("click", () => loadCompareRuns({ clearCache: true }));
  $("deleteSelectedRunsBtn").addEventListener("click", () => handleDeleteRuns([...state.checkedRuns]));
  $("runFilter").addEventListener("input", renderRunsList);

  $("loadIntoCompareBtn")?.addEventListener("click", async () => {
    if (!state.selectedResult) return;
    const btn = $("loadIntoCompareBtn");
    const orig = btn.textContent;
    btn.disabled = true;
    btn.textContent = "Loading…";
    try {
      await hooks.loadResultIntoCompare(state.selectedResult, state.selectedRun || "");
    } catch (err) {
      showErrorModal({ title: "Failed to load run into Compare", errors: [err.message] });
    } finally {
      btn.textContent = orig;
      btn.disabled = !(state.env && state.env.comfyui);
    }
  });

  $("copyMdBtn").addEventListener("click", async () => {
    if (!state.selectedRun || !state.selectedResult) return;
    const md = buildRunMarkdown(state.selectedRun, state.selectedResult);
    const copied = await copyTextToClipboard(md);
    if (copied) {
      const btn = $("copyMdBtn");
      const orig = btn.textContent;
      btn.textContent = "Copied ✓";
      setTimeout(() => { btn.textContent = orig; }, 1600);
    } else {
      openMarkdownFallbackModal(md);
    }
  });

  initABViewer();
}
