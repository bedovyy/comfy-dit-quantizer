/**
 * Results & Visual A/B Comparison workspace:
 * - Saved Runs sidebar (with single & batch delete)
 * - Overview dashboard tables + Copy Markdown summary
 * - 2-stage flow: Preview Grid <-> Max-Square A/B Split / Side-by-Side / 5× Diff
 *   with Fit, discrete 25%–200% zoom stops, Ctrl+Wheel zoom, Space+Drag pan,
 *   Auto-Swap, and dual A/B metrics.
 */
import { api } from "../api.js";
import {
  $, copyTextToClipboard, esc, fillSelectOptions, fix, fmtGiB, hooks, isNil, sci,
  state, stepOf,
} from "./state.js";
import {
  confirmDeleteRuns, isAnyModalOpen, openMarkdownFallbackModal, showErrorModal,
} from "./modals.js";

// ---------------------------------------------------------------------------
// Saved Runs List + Delete
// ---------------------------------------------------------------------------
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
      if (state.runs.length) {
        await selectCompareRun(state.runs[0].name);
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
  const list = q
    ? state.runs.filter((r) => {
        const hay = [
          r.name, r.display_title, r.ref_label,
          ...(r.cand_labels || []), ...(r.models || []),
        ].filter(Boolean).join(" ").toLowerCase();
        return hay.includes(q);
      })
    : state.runs;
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
// Markdown Summary Export
// ---------------------------------------------------------------------------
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

  const pxSum = res.pixel_summary || [];
  if (pxSum.length) {
    const cols = [
      ["px_psnr", "PSNR ↑", 2],
      ["px_ms_ssim", "MS-SSIM ↑", 4],
      ["px_lpips", "LPIPS ↓", 4],
      ["px_dists", "DISTS ↓", 4],
      ["px_lpips_patch", "Patch LP ↓", 4],
      ["px_lpips_max", "LPIPS max ↓", 4],
    ].filter(([k]) => pxSum.some((r) => !isNil(r[k])));
    const hdr = ["Model", ...cols.map(([, l]) => l), ...(hasSpeed ? ["Speed"] : []), ...(hasSize ? ["Size"] : [])];
    lines.push("#### Pixel Perceptual Quality (final step)", "");
    lines.push("| " + hdr.join(" | ") + " |");
    lines.push("| " + hdr.map((_, i) => (i === 0 ? "---" : "---:")).join(" | ") + " |");
    for (const r of pxSum) {
      const cells = [
        `\`${r.model}\``,
        ...cols.map(([k, , d]) => fix(r[k], d)),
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
        ...cols.map(([k, , f]) => f(r[k])),
        ...(hasSpeed ? [fmtSpeed(r.model)] : []),
        ...(hasSize ? [fmtSize(r.model)] : []),
      ];
      lines.push("| " + cells.join(" | ") + " |");
    }
    lines.push("");
  }
  return lines.join("\n").trim() + "\n";
}

// ---------------------------------------------------------------------------
// Results Dashboard Tables
// ---------------------------------------------------------------------------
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

  const pills = [
    `<span class="pill accent">ref: ${esc(refName || "?")}</span>`,
    `<span class="pill">${(res.samples || []).length} samples</span>`,
  ];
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
    return `<td class="num${cls}" title="${esc(tip)}">${fix(sec, 2)}s${spdStr}</td>`;
  };
  const sizeCell = (modelName) => {
    const b = sizeMap[modelName];
    if (!b) return `<td class="num muted">–</td>`;
    const pct = refBytes ? ` (${Math.round((100 * b) / refBytes)}%)` : "";
    return `<td class="num">${fmtGiB(b)}${pct}</td>`;
  };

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
    ].filter((c) => pxSum.some((r) => !isNil(r[c.k])));

    const best = {};
    for (const c of pxCols) {
      const vals = pxSum.map((r) => r[c.k]).filter((v) => !isNil(v));
      if (vals.length > 1) best[c.k] = c.hi ? Math.max(...vals) : Math.min(...vals);
    }

    h += `<div class="section-title"><span>1 · Pixel Perceptual Quality (final step)</span><span class="hint">green = best · speed = steady excl. 1st</span></div>`;
    h += `<div class="tbl-wrap"><table class="tbl"><thead><tr><th>model</th>` +
      pxCols.map((c) => `<th>${c.lbl}</th>`).join("") +
      (hasSpeed ? `<th title="Steady-state s/img (excl. 1st warmup sample, includes latent capture)">speed</th>` : "") +
      (hasSize ? `<th>size</th>` : "") +
      `</tr></thead><tbody>`;
    for (const row of pxSum) {
      h += `<tr class="click" data-pick-b="${esc(row.model)}"><td class="model-col" title="${esc(row.model)}"><strong>${esc(row.model)}</strong></td>`;
      for (const c of pxCols) {
        const v = row[c.k];
        let cls = "num";
        if (!isNil(v) && best[c.k] !== undefined && Math.abs(v - best[c.k]) < 1e-9) cls += " best";
        else if (c.k === "px_lpips_patch" && !isNil(v) && v >= 0.45) cls += " bad";
        h += `<td class="${cls}">${fix(v, c.d)}</td>`;
      }
      if (hasSpeed) h += speedCell(row.model);
      if (hasSize) h += sizeCell(row.model);
      h += `</tr>`;
    }
    h += `</tbody></table></div>`;
  }

  const pw = res.pairwise || [];
  if (pw.length) {
    const base = pw[0].baseline || "baseline";
    h += `<div class="section-title"><span>2 · Paired Head-to-Head vs ${esc(base)}</span><span class="hint">wins/n (mean delta)</span></div>`;
    h += `<div class="tbl-wrap"><table class="tbl"><thead><tr><th>model</th><th>snr</th><th>lpips</th><th>patch_lp</th><th>dists</th><th>ms_ssim</th></tr></thead><tbody>`;
    const fmtPair = (m, key, d, unit = "") => {
      const s = m && m[key];
      if (!s) return `<td class="num muted">–</td>`;
      const winRatio = s.n ? s.wins / s.n : 0;
      const cls = winRatio >= 0.65 ? "best" : (winRatio <= 0.35 ? "bad" : "");
      const sign = s.mean_delta >= 0 ? "+" : "";
      return `<td class="num ${cls}">${s.wins}/${s.n} (${sign}${fix(s.mean_delta, d)}${unit})</td>`;
    };
    for (const item of pw) {
      const m = item.metrics || {};
      h += `<tr><td class="model-col" title="${esc(item.model)}"><strong>${esc(item.model)}</strong></td>` +
        fmtPair(m, "snr_db", 2, " dB") +
        fmtPair(m, "px_lpips", 4) +
        fmtPair(m, "px_lpips_patch", 4) +
        fmtPair(m, "px_dists", 4) +
        fmtPair(m, "px_ms_ssim", 4) + `</tr>`;
    }
    h += `</tbody></table></div>`;
  }

  const sum = res.summary || [];
  if (sum.length) {
    const latCols = [
      { k: "snr_db", lbl: "snr_db ↑", fmt: (v) => fix(v, 2), hi: true },
      { k: "snr_p10", lbl: "snr_p10 ↑", fmt: (v) => fix(v, 2), hi: true },
      { k: "snr_min", lbl: "snr_min ↑", fmt: (v) => fix(v, 2), hi: true },
      { k: "cos", lbl: "cos ↑", fmt: (v) => fix(v, 5), hi: true },
      { k: "var_ratio", lbl: "var_ratio →1", fmt: (v) => fix(v, 3), hi: null },
      { k: "rel_rmse", lbl: "rel_rmse ↓", fmt: sci, hi: false },
    ].filter((c) => sum.some((r) => !isNil(r[c.k])));

    h += `<div class="section-title"><span>3 · Latent Fidelity (final step)</span></div>`;
    h += `<div class="tbl-wrap"><table class="tbl"><thead><tr><th>model</th>` +
      latCols.map((c) => `<th>${c.lbl}</th>`).join("") +
      (hasSpeed ? `<th>speed</th>` : "") +
      (hasSize ? `<th>size</th>` : "") + `</tr></thead><tbody>`;
    for (const row of sum) {
      h += `<tr class="click" data-pick-b="${esc(row.model)}"><td class="model-col" title="${esc(row.model)}"><strong>${esc(row.model)}</strong></td>`;
      for (const c of latCols) {
        const v = row[c.k];
        let cls = "num";
        if (c.k === "var_ratio" && !isNil(v) && Math.abs(v - 1.0) > 0.03) cls += " bad";
        h += `<td class="${cls}">${c.fmt(v)}</td>`;
      }
      if (hasSpeed) h += speedCell(row.model);
      if (hasSize) h += sizeCell(row.model);
      h += `</tr>`;
    }
    h += `</tbody></table></div>`;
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
    h += `<details class="drawer mt-md"><summary>Per-sample metrics (${merged.length} rows — click a row to inspect in A/B viewer)</summary><div class="drawer-body tbl-wrap">`;
    h += `<table class="tbl"><thead><tr><th>model</th><th>sample</th><th>snr</th><th>lpips</th><th>patch_lp</th><th>dists</th><th>ms_ssim</th><th>psnr</th>` +
      (hasPerSampleSec ? `<th>sec</th>` : "") + `</tr></thead><tbody>`;
    for (const r of merged) {
      let secTd = "";
      if (hasPerSampleSec) {
        const mt = timingMap[r.model];
        const sv = mt && mt.per_sample ? mt.per_sample[r.sample] : null;
        const isWu = mt && mt.warmup_sample === r.sample && (mt.n_samples || 0) >= 2;
        secTd = `<td class="num${isWu ? " muted" : ""}"${isWu ? ' title="1st sample (includes warmup)"' : ""}>${isNil(sv) ? "–" : fix(sv, 2) + "s" + (isWu ? " *" : "")}</td>`;
      }
      h += `<tr class="click" data-jump-model="${esc(r.model)}" data-jump-sample="${esc(r.sample)}">
        <td>${esc(r.model)}</td><td>${esc(r.sample)}</td>
        <td class="num">${fix(r.snr_db, 2)}</td>
        <td class="num">${fix(r.px_lpips, 4)}</td>
        <td class="num${!isNil(r.px_lpips_patch) && r.px_lpips_patch >= 0.45 ? " bad" : ""}">${fix(r.px_lpips_patch, 4)}</td>
        <td class="num">${fix(r.px_dists, 4)}</td>
        <td class="num">${fix(r.px_ms_ssim, 4)}</td>
        <td class="num">${fix(r.px_psnr, 2)}</td>
        ${secTd}
      </tr>`;
    }
    h += `</tbody></table></div></details>`;
  }

  $("resTablesCard").innerHTML = h || `<div class="muted">No metric tables found in result JSON.</div>`;

  $("resTablesCard").querySelectorAll("tr[data-pick-b]").forEach((tr) => {
    tr.addEventListener("click", () => {
      const m = tr.dataset.pickB;
      if ([...$("abModelB").options].some((o) => o.value === m)) {
        $("abModelB").value = m;
        state.ab.modelB = m;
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
// 2-Stage Visual Compare (Overview Grid <-> Deep A/B Zoom/Pan Viewer)
// ---------------------------------------------------------------------------
const AB_ZOOM_STOPS = [0.25, 1 / 3, 0.5, 2 / 3, 0.75, 1.0, 1.25, 1.5, 2.0];
const AB_MIN_SCALE = AB_ZOOM_STOPS[0];
const AB_MAX_SCALE = AB_ZOOM_STOPS[AB_ZOOM_STOPS.length - 1];

export function showResultsStage(stage) {
  state.ab.view = stage === "compare" ? "compare" : "overview";
  const inCompare = state.ab.view === "compare";
  if (!inCompare && state.ab.fullscreen) {
    exitABFullscreen();
  }
  $("resOverview").classList.toggle("hidden", inCompare);
  $("abSection").classList.toggle("hidden", !inCompare);
  $("resultsPane").classList.toggle("scrollable", !inCompare);
  if (inCompare) {
    requestAnimationFrame(() => applyABTransform());
  }
}

function updateABFullscreenUI() {
  const on = Boolean(state.ab.fullscreen);
  const btn = $("abFullscreenBtn");
  if (btn) {
    btn.classList.toggle("active-toggle", on);
    btn.textContent = on ? "✕ Exit" : "⛶ Fullscreen";
    btn.title = on ? "Exit fullscreen (Esc / F)" : "Fullscreen A/B viewer (F)";
  }
}

async function enterABFullscreen() {
  const sec = $("abSection");
  if (!sec || state.ab.view !== "compare") return;
  state.ab.fullscreen = true;
  sec.classList.add("ab-fullscreen");
  document.body.classList.add("ab-is-fullscreen");
  updateABFullscreenUI();
  if (sec.requestFullscreen && !document.fullscreenElement) {
    try {
      await sec.requestFullscreen();
    } catch (_) {
      // Fallback: CSS .ab-fullscreen overlay keeps fullscreen active
    }
  }
  requestAnimationFrame(() => applyABTransform());
}

async function exitABFullscreen() {
  const sec = $("abSection");
  state.ab.fullscreen = false;
  if (sec) sec.classList.remove("ab-fullscreen");
  document.body.classList.remove("ab-is-fullscreen");
  updateABFullscreenUI();
  if (document.fullscreenElement && document.exitFullscreen) {
    try {
      await document.exitFullscreen();
    } catch (_) {}
  }
  requestAnimationFrame(() => applyABTransform());
}

function toggleABFullscreen() {
  if (state.ab.fullscreen) exitABFullscreen();
  else enterABFullscreen();
}

function getABNaturalDims() {
  const imgA = $("abImgA");
  const sideA = $("abSideImgA");
  const w = (imgA && imgA.naturalWidth) || (sideA && sideA.naturalWidth) || 0;
  const h = (imgA && imgA.naturalHeight) || (sideA && sideA.naturalHeight) || 0;
  return { w, h };
}

function syncABNaturalSizes() {
  const { w, h } = getABNaturalDims();
  if (!w || !h) return false;
  const pxW = `${w}px`;
  const pxH = `${h}px`;
  $("abImgA").style.width = pxW;
  $("abImgA").style.height = pxH;
  $("abSideImgA").style.width = pxW;
  $("abSideImgA").style.height = pxH;
  $("abSideImgB").style.width = pxW;
  $("abSideImgB").style.height = pxH;
  $("abDiffCanvas").style.width = pxW;
  $("abDiffCanvas").style.height = pxH;
  return true;
}

function computeABFitScale() {
  const vp = $("abViewport");
  const { w, h } = getABNaturalDims();
  if (!vp || !w || !h) return null;
  let availW, availH;
  if (state.ab.mode === "side") {
    const paneA = $("abSidePaneA");
    const pw = (paneA && paneA.clientWidth) || Math.floor((vp.clientWidth - 2) / 2);
    const ph = (paneA && paneA.clientHeight) || vp.clientHeight;
    availW = Math.max(64, pw - 12);
    availH = Math.max(64, ph - 12);
  } else {
    availW = Math.max(64, vp.clientWidth - 28);
    availH = Math.max(64, vp.clientHeight - 28);
  }
  const raw = Math.min(availW / w, availH / h);
  return Math.max(0.05, Math.min(4.0, raw));
}

function setABFitMode() {
  state.ab.fitMode = true;
  state.ab.panX = 0;
  state.ab.panY = 0;
  applyABTransform();
}

function applyABTransform() {
  const hasDims = syncABNaturalSizes();
  if (state.ab.fitMode && hasDims) {
    const fs = computeABFitScale();
    if (fs !== null) state.ab.scale = fs;
  }
  const s = state.ab.scale;
  const tf = `translate(${state.ab.panX.toFixed(1)}px, ${state.ab.panY.toFixed(1)}px) scale(${s.toFixed(4)})`;
  const op = hasDims ? "1" : "0";
  $("abTransformLayer").style.transform = tf;
  $("abTransformLayer").style.opacity = op;
  const sideA = $("abSideLayerA");
  const sideB = $("abSideLayerB");
  if (sideA) { sideA.style.transform = tf; sideA.style.opacity = op; }
  if (sideB) { sideB.style.transform = tf; sideB.style.opacity = op; }
  $("abZoomFit").classList.toggle("active-toggle", state.ab.fitMode);
  $("abZoomBadge").textContent = hasDims ? `${Math.round(s * 100)}%` : "–";
  $("abZoomBadge").classList.toggle("active-toggle", !state.ab.fitMode && Math.abs(s - 1.0) < 0.005);
  $("abZoomOut").disabled = !state.ab.fitMode && s <= AB_MIN_SCALE + 1e-4;
  $("abZoomIn").disabled = !state.ab.fitMode && s >= AB_MAX_SCALE - 1e-4;
}

function zoomABAt(nextScale, clientX = null, clientY = null) {
  const clamped = Math.max(AB_MIN_SCALE, Math.min(AB_MAX_SCALE, nextScale));
  const oldScale = state.ab.scale || 1.0;
  state.ab.fitMode = false;
  let anchorEl = $("abViewport");
  if (state.ab.mode === "side" && clientX !== null) {
    const paneA = $("abSidePaneA");
    const paneB = $("abSidePaneB");
    if (paneA && paneB) {
      const rA = paneA.getBoundingClientRect();
      anchorEl = clientX <= rA.right ? paneA : paneB;
    }
  }
  if (clientX !== null && clientY !== null && anchorEl) {
    const rect = anchorEl.getBoundingClientRect();
    const cx = clientX - (rect.left + rect.width / 2);
    const cy = clientY - (rect.top + rect.height / 2);
    const ratio = clamped / oldScale;
    state.ab.panX = cx - (cx - state.ab.panX) * ratio;
    state.ab.panY = cy - (cy - state.ab.panY) * ratio;
  } else if (Math.abs(clamped - oldScale) > 1e-4) {
    const ratio = clamped / oldScale;
    state.ab.panX *= ratio;
    state.ab.panY *= ratio;
  }
  state.ab.scale = clamped;
  applyABTransform();
}

function stepABZoom(dir) {
  const cur = state.ab.scale || 1.0;
  let target;
  if (dir > 0) {
    target = AB_ZOOM_STOPS.find((s) => s > cur + 0.005) ?? AB_MAX_SCALE;
  } else {
    const below = AB_ZOOM_STOPS.filter((s) => s < cur - 0.005);
    target = below.length ? below[below.length - 1] : AB_MIN_SCALE;
  }
  zoomABAt(target);
}

function openABCompare(sampleName, preferredModelB = null) {
  const res = state.selectedResult;
  if (!res) return;
  if (preferredModelB && [...$("abModelB").options].some((o) => o.value === preferredModelB)) {
    $("abModelB").value = preferredModelB;
    state.ab.modelB = preferredModelB;
  }
  if (sampleName && [...$("abSample").options].some((o) => o.value === sampleName)) {
    $("abSample").value = sampleName;
    state.ab.sample = sampleName;
  }
  if (state.ab.fitMode) {
    state.ab.panX = 0;
    state.ab.panY = 0;
  }
  showResultsStage("compare");
  renderABStage();
}

function lookupMetrics(res, model, sample, step) {
  const lat = (res.final_rows || []).find((r) => r.model === model && r.sample === sample)
    || (res.rows || []).filter((r) => r.model === model && r.sample === sample).slice(-1)[0]
    || null;
  const pxList = (res.pixel_rows || []).filter((r) => r.model === model && r.sample === sample);
  const px = pxList.find((r) => Number(r.step) === Number(step)) || pxList.slice(-1)[0] || null;
  return { lat, px };
}

function sortedSamplesForAB(res, sortBy) {
  const imgs = res.images || {};
  const sampleSet = new Set();
  for (const byS of Object.values(imgs)) {
    for (const s of Object.keys(byS || {})) sampleSet.add(s);
  }
  const samples = [...sampleSet];
  const ref = res.reference;
  const cands = Object.keys(imgs).filter((m) => m !== ref);
  if (sortBy === "name" || !cands.length) return samples.sort();

  const spec = {
    patch_lpips: { src: "px", k: "px_lpips_patch", desc: true },
    lpips: { src: "px", k: "px_lpips", desc: true },
    dists: { src: "px", k: "px_dists", desc: true },
    snr: { src: "lat", k: "snr_db", desc: false },
  }[sortBy] || { src: "px", k: "px_lpips", desc: true };

  const score = (s) => {
    const vals = cands.map((m) => {
      const mm = lookupMetrics(res, m, s, state.ab.step);
      const obj = spec.src === "px" ? mm.px : mm.lat;
      return obj && !isNil(obj[spec.k]) ? Number(obj[spec.k]) : null;
    }).filter((v) => v !== null);
    if (!vals.length) return spec.desc ? -Infinity : Infinity;
    return spec.desc ? Math.max(...vals) : Math.min(...vals);
  };
  return samples.sort((a, b) => (spec.desc ? score(b) - score(a) : score(a) - score(b)) || a.localeCompare(b));
}

function findImageFile(res, model, sample, step) {
  const files = ((res.images || {})[model] || {})[sample] || [];
  if (!files.length) return null;
  const exact = files.find((f) => stepOf(f) === Number(step));
  return exact || files[files.length - 1];
}

function renderOverviewPreviewGrid() {
  const res = state.selectedResult;
  const run = state.selectedRun;
  const card = $("resPreviewCard");
  const grid = $("resPreviewGrid");
  if (!res || !run) { card.classList.add("hidden"); return; }

  const imgs = res.images || {};
  const imgModels = Object.keys(imgs).filter((m) => Object.keys(imgs[m] || {}).length > 0);
  if (!imgModels.length) { card.classList.add("hidden"); return; }
  card.classList.remove("hidden");

  const sortBy = $("ovSortBy").value;
  $("abSortBy").value = sortBy;
  const samples = sortedSamplesForAB(res, sortBy);
  const thumbModel = $("ovThumbModel").value || res.reference || imgModels[0];
  const ref = res.reference;
  const cands = imgModels.filter((m) => m !== ref);
  const step = state.ab.step;

  $("ovPreviewHint").textContent = `${samples.length} sample(s) · click any preview for A/B Compare`;

  grid.innerHTML = samples.map((s) => {
    const f = findImageFile(res, thumbModel, s, step) || findImageFile(res, imgModels[0], s, step);
    const url = f ? api.compareImageUrl(run, f) : "";
    const inspectModels = (thumbModel !== ref && cands.includes(thumbModel)) ? [thumbModel] : cands;
    let worstLp = null, worstPatch = null, worstDi = null, worstSnr = null;
    for (const m of inspectModels) {
      const mm = lookupMetrics(res, m, s, step);
      if (mm.px) {
        if (!isNil(mm.px.px_lpips)) worstLp = worstLp === null ? mm.px.px_lpips : Math.max(worstLp, mm.px.px_lpips);
        if (!isNil(mm.px.px_lpips_patch)) worstPatch = worstPatch === null ? mm.px.px_lpips_patch : Math.max(worstPatch, mm.px.px_lpips_patch);
        if (!isNil(mm.px.px_dists)) worstDi = worstDi === null ? mm.px.px_dists : Math.max(worstDi, mm.px.px_dists);
      }
      if (mm.lat && !isNil(mm.lat.snr_db)) {
        worstSnr = worstSnr === null ? mm.lat.snr_db : Math.min(worstSnr, mm.lat.snr_db);
      }
    }
    const metrics = [];
    if (worstLp !== null) metrics.push(`<span>LP ${fix(worstLp, 3)}</span>`);
    if (worstPatch !== null) {
      const warnCls = worstPatch >= 0.45 ? ' class="text-warn"' : "";
      metrics.push(`<span${warnCls}>P ${fix(worstPatch, 2)}</span>`);
    }
    if (worstDi !== null) metrics.push(`<span>DI ${fix(worstDi, 3)}</span>`);
    if (worstSnr !== null) metrics.push(`<span>SNR ${fix(worstSnr, 1)}</span>`);
    return `<div class="preview-card" data-open-sample="${esc(s)}">
      <div class="preview-thumb">${url ? `<img src="${url}" loading="lazy" alt="${esc(s)}">` : ""}</div>
      <div class="preview-body">
        <div class="preview-title" title="${esc(s)}">${esc(s)}</div>
        <div class="preview-metrics">${metrics.join("") || '<span class="muted">no metrics</span>'}</div>
      </div>
    </div>`;
  }).join("");

  grid.querySelectorAll(".preview-card[data-open-sample]").forEach((el) => {
    el.addEventListener("click", () => {
      const candB = (thumbModel !== ref && cands.includes(thumbModel)) ? thumbModel : null;
      openABCompare(el.dataset.openSample, candB);
    });
  });
}

function setupABViewer(runName, res) {
  state.ab.fitMode = true;
  state.ab.panX = 0;
  state.ab.panY = 0;
  showResultsStage("overview");
  const summaryRow = state.runs.find((r) => r.name === runName);
  $("abRunPill").textContent = (summaryRow && summaryRow.display_title) || runName;
  $("abRunPill").title = runName;

  const imgs = res.images || {};
  const imgModels = Object.keys(imgs).filter((m) => Object.keys(imgs[m] || {}).length > 0);
  if (imgModels.length < 1) {
    $("resPreviewCard").classList.add("hidden");
    return;
  }

  const ref = res.reference && imgModels.includes(res.reference) ? res.reference : imgModels[0];
  const orderedModels = [ref, ...imgModels.filter((m) => m !== ref).sort()];
  fillSelectOptions($("ovThumbModel"), orderedModels.map((m) => ({
    value: m,
    label: m === ref ? `${m} (ref)` : m,
  })), { preserveValue: false });
  $("ovThumbModel").value = ref;

  fillSelectOptions($("abModelA"), orderedModels, { preserveValue: false });
  fillSelectOptions($("abModelB"), orderedModels, { preserveValue: false });
  $("abModelA").value = ref;
  $("abModelB").value = orderedModels[1] || ref;
  state.ab.modelA = $("abModelA").value;
  state.ab.modelB = $("abModelB").value;

  const stepSet = new Set();
  for (const m of orderedModels) {
    for (const files of Object.values(imgs[m] || {})) {
      for (const f of files || []) {
        const st = stepOf(f);
        if (st >= 0) stepSet.add(st);
      }
    }
  }
  const steps = [...stepSet].sort((a, b) => a - b);
  fillSelectOptions($("abStep"), steps.map((st) => ({ value: String(st), label: `step ${st}` })), { preserveValue: false });
  const lastStep = steps.length ? steps[steps.length - 1] : 0;
  $("abStep").value = String(lastStep);
  state.ab.step = lastStep;

  refreshABSampleSelect();
  renderOverviewPreviewGrid();
}

function refreshABSampleSelect() {
  const res = state.selectedResult;
  if (!res) return;
  const sortBy = $("abSortBy").value;
  const samples = sortedSamplesForAB(res, sortBy);
  fillSelectOptions($("abSample"), samples, { preserveValue: true });
  if (!state.ab.sample || !samples.includes(state.ab.sample)) {
    state.ab.sample = samples[0] || "";
  }
  $("abSample").value = state.ab.sample;
}

function applySplitPosition(pct) {
  const p = Math.max(0, Math.min(100, pct));
  state.ab.splitPct = p;
  $("abRange").value = String(Math.round(p));
  $("abSplitPct").textContent = `${Math.round(p)}%`;
  $("abImgB").style.clipPath = `inset(0 0 0 ${p}%)`;
  $("abDivider").style.left = `${p}%`;
}

function renderABHudAndCard(res, mA, mB, sample, step) {
  const ref = res.reference;
  const isARef = mA === ref;
  const isBRef = mB === ref;
  const infoA = isARef ? null : lookupMetrics(res, mA, sample, step);
  const infoB = isBRef ? null : lookupMetrics(res, mB, sample, step);

  const hudParts = [];
  const primary = infoB || infoA;
  const primaryName = infoB ? mB : mA;
  if (!isARef && !isBRef && mA !== mB && (infoA || infoB)) {
    const fmtSide = (tag, info) => {
      if (!info) return `<span><strong>${tag}</strong> –</span>`;
      const bits = [`<strong>${tag}</strong>`];
      if (info.lat && !isNil(info.lat.snr_db)) bits.push(`SNR ${fix(info.lat.snr_db, 1)}`);
      if (info.px && !isNil(info.px.px_lpips)) bits.push(`LP ${fix(info.px.px_lpips, 3)}`);
      if (info.px && !isNil(info.px.px_lpips_patch)) bits.push(`P ${fix(info.px.px_lpips_patch, 2)}`);
      if (info.px && !isNil(info.px.px_dists)) bits.push(`DI ${fix(info.px.px_dists, 3)}`);
      return `<span>${bits.join(" · ")}</span>`;
    };
    hudParts.push(fmtSide("A", infoA));
    hudParts.push(`<span class="h-sep">|</span>`);
    hudParts.push(fmtSide("B", infoB));
  } else if (primary) {
    hudParts.push(`<span><strong>${esc(primaryName)}</strong> vs ${esc(ref)}</span>`);
    if (primary.lat && !isNil(primary.lat.snr_db)) {
      const snr = primary.lat.snr_db;
      const c = snr >= 15 ? "h-ok" : (snr < 9 ? "h-err" : "");
      hudParts.push(`<span class="${c}">SNR ${fix(snr, 2)} dB</span>`);
    }
    if (primary.px) {
      if (!isNil(primary.px.px_lpips)) hudParts.push(`<span>LP ${fix(primary.px.px_lpips, 4)}</span>`);
      if (!isNil(primary.px.px_lpips_patch)) {
        const pv = primary.px.px_lpips_patch;
        hudParts.push(`<span class="${pv >= 0.45 ? "h-warn" : ""}">Patch ${fix(pv, 3)}</span>`);
      }
      if (!isNil(primary.px.px_dists)) hudParts.push(`<span>DISTS ${fix(primary.px.px_dists, 4)}</span>`);
      if (!isNil(primary.px.px_ms_ssim)) hudParts.push(`<span>MS ${fix(primary.px.px_ms_ssim, 4)}</span>`);
    }
  } else {
    hudParts.push(`<span>Reference (${esc(ref)})</span>`);
  }
  const showHud = $("abHudToggle").checked;
  $("abHud").innerHTML = hudParts.join("");
  $("abHud").classList.toggle("hidden", !showHud);

  const rows = [
    ["SNR (dB)", "lat", "snr_db", 2, true],
    ["LPIPS ↓", "px", "px_lpips", 4, false],
    ["Patch LP ↓", "px", "px_lpips_patch", 4, false],
    ["DISTS ↓", "px", "px_dists", 4, false],
    ["MS-SSIM ↑", "px", "px_ms_ssim", 4, true],
    ["PSNR ↑", "px", "px_psnr", 2, true],
    ["Cosine ↑", "lat", "cos", 5, true],
    ["Var Ratio", "lat", "var_ratio", 3, null],
  ];
  let card = `<div class="ab-card-title">${esc(sample)} · step ${esc(step)}</div>`;
  const promptObj = (res.samples || []).find((s) => s.name === sample);
  if (promptObj && promptObj.prompt) {
    card += `<div class="ab-prompt-box">${esc(promptObj.prompt)}</div>`;
  }
  const timingMap = res.timing || {};
  const secOf = (m) => (timingMap[m] && timingMap[m].per_sample ? timingMap[m].per_sample[sample] : null);

  if (!isARef && !isBRef && mA !== mB) {
    const fmtDelta = (diff, d, suffix = "") => {
      if (isNil(diff)) return "";
      const dd = Math.min(d, 4);
      const sign = diff > 0 ? "+" : "";
      return `${sign}${Number(diff).toFixed(dd)}${suffix}`;
    };
    card += `<div class="ab-card-sub"><strong>A:</strong> ${esc(mA)}<br><strong>B:</strong> ${esc(mB)}<br>vs ${esc(ref)}</div>`;
    card += `<table class="ab-metric-cmp"><thead><tr><th>metric</th><th>A</th><th>B</th><th>Δ (B−A)</th></tr></thead><tbody>`;
    for (const [label, src, key, d, hi] of rows) {
      const va = infoA && infoA[src] ? infoA[src][key] : null;
      const vb = infoB && infoB[src] ? infoB[src][key] : null;
      if (isNil(va) && isNil(vb)) continue;
      let clsA = "", clsB = "", deltaStr = "–";
      if (!isNil(va) && !isNil(vb)) {
        const diff = Number(vb) - Number(va);
        deltaStr = fmtDelta(diff, d);
        if (hi !== null && Math.abs(diff) > 1e-9) {
          const bWins = hi ? diff > 0 : diff < 0;
          clsA = bWins ? "lose" : "win";
          clsB = bWins ? "win" : "lose";
        }
      }
      card += `<tr><td>${label}</td><td class="${clsA}">${fix(va, d)}</td><td class="${clsB}">${fix(vb, d)}</td><td class="delta ${clsB}">${deltaStr}</td></tr>`;
    }
    const sA = secOf(mA);
    const sB = secOf(mB);
    if (!isNil(sA) || !isNil(sB)) {
      let tClsA = "", tClsB = "", tDelta = "–";
      if (!isNil(sA) && !isNil(sB)) {
        const dt = Number(sB) - Number(sA);
        tDelta = fmtDelta(dt, 2, "s");
        if (Math.abs(dt) > 0.005) {
          const bFaster = dt < 0;
          tClsA = bFaster ? "lose" : "win";
          tClsB = bFaster ? "win" : "lose";
        }
      }
      card += `<tr><td>Gen time</td><td class="${tClsA}">${isNil(sA) ? "–" : fix(sA, 2) + "s"}</td><td class="${tClsB}">${isNil(sB) ? "–" : fix(sB, 2) + "s"}</td><td class="delta ${tClsB}">${tDelta}</td></tr>`;
    }
    card += `</tbody></table>`;
  } else {
    const sideLabel = (!isARef && isBRef) ? `A: ${mA} vs ${ref}` : `B: ${primaryName} vs ${ref}`;
    card += `<div class="ab-card-sub">${esc(sideLabel)}</div>`;
    for (const [label, src, key, d] of rows) {
      const v = primary && primary[src] ? primary[src][key] : null;
      if (isNil(v)) continue;
      card += `<div class="ab-metric-row"><span class="mk">${label}</span><span class="mv">${fix(v, d)}</span></div>`;
    }
    const sP = secOf(primaryName);
    const sR = secOf(ref);
    if (!isNil(sP)) {
      const refBit = !isNil(sR) ? ` (ref ${fix(sR, 2)}s)` : "";
      card += `<div class="ab-metric-row"><span class="mk">Gen time</span><span class="mv">${fix(sP, 2)}s${refBit}</span></div>`;
    }
  }
  card += `<div class="ab-controls-hint">Ctrl+Wheel: zoom · Space+Drag: pan<br>Double-click / 0: Fit · ←/→: sample · F: Fullscreen · Esc: Back</div>`;
  $("abMetricsCard").innerHTML = card;
}

function render5xDiffCanvas(imgA, imgB) {
  const canvas = $("abDiffCanvas");
  const w = imgA.naturalWidth;
  const h = imgA.naturalHeight;
  if (!w || !h || !imgB.naturalWidth) return;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(imgA, 0, 0, w, h);
  const dA = ctx.getImageData(0, 0, w, h).data;
  ctx.drawImage(imgB, 0, 0, w, h);
  const dB = ctx.getImageData(0, 0, w, h).data;
  const out = ctx.createImageData(w, h);
  const dst = out.data;
  const gain = 5.0;
  for (let i = 0; i < dA.length; i += 4) {
    const e = ((Math.abs(dA[i] - dB[i]) + Math.abs(dA[i + 1] - dB[i + 1]) + Math.abs(dA[i + 2] - dB[i + 2])) / 3.0) * gain;
    const mag = Math.min(1.0, e / 255.0);
    dst[i] = Math.round(Math.min(1.0, mag * 2.5) * 255);
    dst[i + 1] = Math.round(Math.max(0.0, Math.min(1.0, (mag - 0.35) * 2.2)) * 255);
    dst[i + 2] = Math.round(Math.max(0.0, Math.min(1.0, (mag - 0.72) * 3.5)) * 255);
    dst[i + 3] = 255;
  }
  ctx.putImageData(out, 0, 0);
}

function preloadImage(url) {
  if (!url) return Promise.resolve(null);
  return new Promise((resolve) => {
    const im = new Image();
    im.onload = () => {
      if (im.decode) im.decode().then(() => resolve(im)).catch(() => resolve(im));
      else resolve(im);
    };
    im.onerror = () => resolve(null);
    im.src = url;
  });
}

function renderABStage() {
  const res = state.selectedResult;
  const run = state.selectedRun;
  if (!res || !run) return;

  const mA = $("abModelA").value;
  const mB = $("abModelB").value;
  const sample = $("abSample").value;
  const step = Number($("abStep").value);
  state.ab.modelA = mA;
  state.ab.modelB = mB;
  state.ab.sample = sample;
  state.ab.step = step;

  const fA = findImageFile(res, mA, sample, step);
  const fB = findImageFile(res, mB, sample, step);
  const urlA = fA ? api.compareImageUrl(run, fA) : "";
  const urlB = fB ? api.compareImageUrl(run, fB) : "";

  const mode = state.ab.mode;
  const isSide = mode === "side";
  $("abModeSplit").classList.toggle("active-toggle", mode === "split");
  $("abModeSide").classList.toggle("active-toggle", isSide);
  $("abModeDiff").classList.toggle("active-toggle", mode === "diff");
  $("abViewport").classList.toggle("side-mode", isSide);
  $("abTransformLayer").classList.toggle("hidden", isSide);
  $("abSplitCanvas").classList.toggle("hidden", mode !== "split");
  $("abSideGrid").classList.toggle("hidden", !isSide);
  $("abDiffWrap").classList.toggle("hidden", mode !== "diff");
  $("abSliderControls").classList.toggle("hidden", mode !== "split");

  $("abTagA").textContent = mode === "diff" ? `5× |${mA} − ${mB}|` : `A: ${mA}`;
  $("abTagB").textContent = `B: ${mB}`;
  $("abTagB").classList.toggle("hidden", mode === "diff");

  renderABHudAndCard(res, mA, mB, sample, step);
  if (getABNaturalDims().w > 0) {
    applyABTransform();
  }

  const seq = ++state.abLoadSeq;
  Promise.all([preloadImage(urlA), preloadImage(urlB)]).then(() => {
    if (seq !== state.abLoadSeq) return;
    const imgA = $("abImgA");
    const imgB = $("abImgB");
    if (state.ab.fitMode) {
      state.ab.panX = 0;
      state.ab.panY = 0;
    }
    if (urlA) { imgA.src = urlA; $("abSideImgA").src = urlA; }
    if (urlB) { imgB.src = urlB; $("abSideImgB").src = urlB; }
    requestAnimationFrame(() => {
      if (seq !== state.abLoadSeq) return;
      applySplitPosition(state.ab.splitPct);
      applyABTransform();
      if (state.ab.mode === "diff" && imgA.naturalWidth && imgB.naturalWidth) {
        render5xDiffCanvas(imgA, imgB);
      }
    });
  });
}

// ---------------------------------------------------------------------------
// Event Wiring
// ---------------------------------------------------------------------------
export function initResults() {
  $("refreshRuns").addEventListener("click", () => loadCompareRuns({ clearCache: true }));
  $("deleteSelectedRunsBtn").addEventListener("click", () => handleDeleteRuns([...state.checkedRuns]));
  $("runFilter").addEventListener("input", renderRunsList);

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

  const vp = $("abViewport");
  const canvas = $("abSplitCanvas");

  const setSplitFromClientX = (clientX) => {
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0) return;
    applySplitPosition(((clientX - rect.left) / rect.width) * 100);
  };

  vp.addEventListener("wheel", (e) => {
    if (!e.ctrlKey && !e.metaKey) return;
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.18 : (1 / 1.18);
    zoomABAt(state.ab.scale * factor, e.clientX, e.clientY);
  }, { passive: false });

  vp.addEventListener("dblclick", () => setABFitMode());

  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver(() => {
      if (state.view === "results" && state.ab.view === "compare" && state.ab.fitMode) {
        applyABTransform();
      }
    }).observe(vp);
  }

  vp.addEventListener("pointerdown", (e) => {
    const wantPan = state.ab.spaceDown || e.button === 1 || state.ab.mode !== "split";
    if (wantPan) {
      e.preventDefault();
      state.ab.panning = true;
      state.ab.panStartX = e.clientX;
      state.ab.panStartY = e.clientY;
      state.ab.panOrigX = state.ab.panX;
      state.ab.panOrigY = state.ab.panY;
      vp.classList.add("panning");
      try { vp.setPointerCapture(e.pointerId); } catch (_) {}
      return;
    }
    if (state.ab.mode === "split" && e.button === 0) {
      state.ab.dragging = true;
      try { vp.setPointerCapture(e.pointerId); } catch (_) {}
      setSplitFromClientX(e.clientX);
    }
  });

  vp.addEventListener("pointermove", (e) => {
    if (state.ab.panning) {
      state.ab.panX = state.ab.panOrigX + (e.clientX - state.ab.panStartX);
      state.ab.panY = state.ab.panOrigY + (e.clientY - state.ab.panStartY);
      applyABTransform();
    } else if (state.ab.dragging) {
      setSplitFromClientX(e.clientX);
    }
  });

  const endPointer = () => {
    state.ab.dragging = false;
    state.ab.panning = false;
    vp.classList.remove("panning");
  };
  vp.addEventListener("pointerup", endPointer);
  vp.addEventListener("pointercancel", endPointer);

  const stepSample = (delta) => {
    const sel = $("abSample");
    if (!sel.options.length) return;
    const next = (sel.selectedIndex + delta + sel.options.length) % sel.options.length;
    sel.selectedIndex = next;
    renderABStage();
  };

  document.addEventListener("fullscreenchange", () => {
    const sec = $("abSection");
    if (!document.fullscreenElement && state.ab.fullscreen) {
      state.ab.fullscreen = false;
      if (sec) sec.classList.remove("ab-fullscreen");
      document.body.classList.remove("ab-is-fullscreen");
      updateABFullscreenUI();
      requestAnimationFrame(() => applyABTransform());
    } else if (document.fullscreenElement === sec) {
      state.ab.fullscreen = true;
      sec.classList.add("ab-fullscreen");
      document.body.classList.add("ab-is-fullscreen");
      updateABFullscreenUI();
      requestAnimationFrame(() => applyABTransform());
    }
  });

  document.addEventListener("keydown", (e) => {
    if (state.view !== "results" || state.ab.view !== "compare") return;
    if (e.key === "Escape" && state.ab.fullscreen && !isAnyModalOpen()) {
      e.preventDefault();
      exitABFullscreen();
      return;
    }
    if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
    if (e.code === "Space") {
      e.preventDefault();
      state.ab.spaceDown = true;
      vp.classList.add("pan-ready");
    } else if (e.key === "ArrowLeft") {
      stepSample(-1);
    } else if (e.key === "ArrowRight") {
      stepSample(1);
    } else if (e.key === "0") {
      setABFitMode();
    } else if (e.key === "f" || e.key === "F") {
      e.preventDefault();
      toggleABFullscreen();
    } else if (e.key === "Escape" && !isAnyModalOpen()) {
      showResultsStage("overview");
    }
  });
  document.addEventListener("keyup", (e) => {
    if (e.code === "Space") {
      state.ab.spaceDown = false;
      vp.classList.remove("pan-ready");
    }
  });

  $("abBackBtn").addEventListener("click", () => showResultsStage("overview"));
  $("ovSortBy").addEventListener("change", () => {
    $("abSortBy").value = $("ovSortBy").value;
    refreshABSampleSelect();
    renderOverviewPreviewGrid();
  });
  $("ovThumbModel").addEventListener("change", renderOverviewPreviewGrid);
  $("abRange").addEventListener("input", (e) => applySplitPosition(Number(e.target.value)));
  $("abSortBy").addEventListener("change", () => {
    $("ovSortBy").value = $("abSortBy").value;
    refreshABSampleSelect();
    renderOverviewPreviewGrid();
    renderABStage();
  });

  // Auto-swap A <-> B if user picks the same model on both sides
  $("abModelA").addEventListener("change", () => {
    const nextA = $("abModelA").value;
    if (nextA && nextA === state.ab.modelB && state.ab.modelA && state.ab.modelA !== nextA) {
      $("abModelB").value = state.ab.modelA;
    }
    renderABStage();
  });
  $("abModelB").addEventListener("change", () => {
    const nextB = $("abModelB").value;
    if (nextB && nextB === state.ab.modelA && state.ab.modelB && state.ab.modelB !== nextB) {
      $("abModelA").value = state.ab.modelB;
    }
    renderABStage();
  });
  $("abSwapModels").addEventListener("click", () => {
    const a = $("abModelA").value;
    const b = $("abModelB").value;
    if (!a || !b || a === b) return;
    $("abModelA").value = b;
    $("abModelB").value = a;
    renderABStage();
  });
  for (const id of ["abSample", "abStep", "abHudToggle"]) {
    $(id).addEventListener("change", renderABStage);
  }
  $("abPrevSample").addEventListener("click", () => stepSample(-1));
  $("abNextSample").addEventListener("click", () => stepSample(1));

  $("abModeSplit").addEventListener("click", () => { state.ab.mode = "split"; renderABStage(); });
  $("abModeSide").addEventListener("click", () => { state.ab.mode = "side"; renderABStage(); });
  $("abModeDiff").addEventListener("click", () => { state.ab.mode = "diff"; renderABStage(); });
  $("abZoomIn").addEventListener("click", () => stepABZoom(1));
  $("abZoomOut").addEventListener("click", () => stepABZoom(-1));
  $("abZoomBadge").addEventListener("click", () => {
    state.ab.panX = 0;
    state.ab.panY = 0;
    zoomABAt(1.0);
  });
  $("abZoomFit").addEventListener("click", setABFitMode);
  $("abFullscreenBtn").addEventListener("click", toggleABFullscreen);
}
