/**
 * Modal dialogs: Error, Overwrite Guard, Delete Runs, Unsaved Edits,
 * Hessian Cache Manager, and Markdown Copy fallback.
 */
import { api } from "../api.js";
import { $, esc, fmtBytes, hooks, renderTimeEstBox } from "./state.js";

// ---------------------------------------------------------------------------
// Error Modal
// ---------------------------------------------------------------------------
export function showErrorModal({ title = "Error", code = null, errors = [], cmd = "", detail = "" }) {
  $("modalTitle").textContent = title;
  const codeEl = $("modalCode");
  if (code !== null && code !== undefined) {
    codeEl.textContent = `exit ${code}`;
    codeEl.classList.remove("hidden");
  } else {
    codeEl.classList.add("hidden");
  }
  const list = (Array.isArray(errors) ? errors : [errors]).filter(Boolean);
  $("modalErrors").innerHTML = (list.length ? list : ["Unexpected error"])
    .map((e) => `<li>${esc(e)}</li>`)
    .join("");
  if (cmd) {
    $("modalCmd").textContent = cmd;
    $("modalCmdWrap").classList.remove("hidden");
  } else {
    $("modalCmdWrap").classList.add("hidden");
  }
  if (detail) {
    $("modalDetail").textContent = detail;
    $("modalDetailWrap").classList.remove("hidden");
    $("modalDetailWrap").open = list.length <= 1;
  } else {
    $("modalDetailWrap").classList.add("hidden");
  }
  $("errorModal").classList.add("open");
}

export function closeErrorModal() {
  $("errorModal").classList.remove("open");
}

// ---------------------------------------------------------------------------
// Overwrite Confirm Modal
// ---------------------------------------------------------------------------
let _owResolve = null;

export function confirmOverwrite(dstInfo, { timing = null } = {}) {
  return new Promise((resolve) => {
    _owResolve = resolve;
    const mb = dstInfo.size_bytes ? (dstInfo.size_bytes / (1024 * 1024)) : 0;
    const szStr = mb >= 1024 ? `${(mb / 1024).toFixed(2)} GiB` : `${mb.toFixed(1)} MiB`;
    const meta = [dstInfo.size_bytes ? `Size: ${szStr}` : "", dstInfo.mtime ? `Modified: ${dstInfo.mtime}` : ""].filter(Boolean).join(" · ");
    $("owMessage").innerHTML = `<strong>Warning:</strong> The destination checkpoint already exists on disk. Overwriting will replace it permanently.${meta ? `<div class="modal-note mono">${esc(meta)}</div>` : ""}`;
    $("owPath").textContent = dstInfo.path || dstInfo.normalized || "";

    const tBox = $("owTimingBox");
    if (tBox) {
      if (timing && timing.display) {
        renderTimeEstBox(tBox, timing);
        if (timing.slow) {
          tBox.innerHTML += `<div class="time-est-slow-banner">⏱ This operation may take a while (${esc(timing.display)}).</div>`;
        }
      } else {
        tBox.classList.add("hidden");
        tBox.innerHTML = "";
      }
    }

    const renBtn = $("owRename");
    const renInfo = $("owRenameInfo");
    const renNorm = dstInfo.rename_normalized || "";
    const renSuf = dstInfo.rename_suffix || "";
    if (renNorm) {
      renBtn.classList.remove("hidden");
      renBtn.textContent = renSuf ? `Rename to …${renSuf} & Run` : "Rename & Run";
      renBtn.title = dstInfo.rename_path || renNorm;
      const shortName = renNorm.split("/").pop() || renNorm;
      renInfo.classList.remove("hidden");
      renInfo.innerHTML = `<strong>Rename &amp; Run</strong> saves as <span class="mono" title="${esc(dstInfo.rename_path || renNorm)}">${esc(shortName)}</span>`;
    } else {
      renBtn.classList.add("hidden");
      renInfo.classList.add("hidden");
      renInfo.innerHTML = "";
    }
    $("overwriteModal").classList.add("open");
  });
}

export function closeOverwriteModal(choice) {
  $("overwriteModal").classList.remove("open");
  if (_owResolve) {
    const fn = _owResolve;
    _owResolve = null;
    const normalized = choice === true ? "overwrite" : (choice === false || !choice ? "cancel" : String(choice));
    fn(normalized);
  }
}

// ---------------------------------------------------------------------------
// Patch Save Confirm Modal (surfaces estimated duration for non-trivial patches)
// ---------------------------------------------------------------------------
let _pcResolve = null;

export function confirmPatchSave({ dstNorm = "", dstPath = "", summary = null, timing = null } = {}) {
  return new Promise((resolve) => {
    _pcResolve = resolve;
    const s = summary || {};
    const parts = [];
    if (s.modified_layers) parts.push(`${s.modified_layers} modified`);
    if (s.replaced_layers) parts.push(`${s.replaced_layers} replaced`);
    if (s.dropped_layers) parts.push(`${s.dropped_layers} dropped`);
    if (s.downcast_tensors) parts.push(`${s.downcast_tensors} FP32 downcast`);
    if (s.est_output_bytes) parts.push(`output ~${fmtBytes(s.est_output_bytes)}`);
    const isSlow = Boolean(timing && timing.slow);
    $("pcPill").textContent = isSlow ? "time-consuming" : "save check";
    $("pcPill").className = "pill " + (isSlow ? "warn" : "cyan");
    $("pcMessage").innerHTML =
      `<strong>Apply patch and write new checkpoint?</strong>` +
      (parts.length ? `<div class="modal-note mono">${esc(parts.join(" · "))}</div>` : "") +
      (isSlow
        ? `<div class="modal-note text-warn"><strong>⏱ This operation may take a while</strong> — streaming large checkpoint tensors or running conversions.</div>`
        : "");
    $("pcPath").textContent = dstPath || dstNorm || "";
    const tBox = $("pcTimingBox");
    if (tBox) {
      if (timing && timing.display) renderTimeEstBox(tBox, timing);
      else { tBox.classList.add("hidden"); tBox.innerHTML = ""; }
    }
    $("patchConfirmModal").classList.add("open");
  });
}

export function closePatchConfirmModal(confirmed) {
  $("patchConfirmModal")?.classList.remove("open");
  if (_pcResolve) {
    const fn = _pcResolve;
    _pcResolve = null;
    fn(Boolean(confirmed));
  }
}

// ---------------------------------------------------------------------------
// Delete Saved Runs Confirm Modal (with refcount-aware cache preference)
// ---------------------------------------------------------------------------
const DEL_PRUNE_STORAGE_KEY = "dq_del_prune_cache";
let _delRunResolve = null;
let _delRunOrphanBytes = 0;
let _delRunOrphanCount = 0;

function readDeletePrunePref() {
  try {
    return localStorage.getItem(DEL_PRUNE_STORAGE_KEY) === "1";
  } catch (_) {
    return false;
  }
}

function saveDeletePrunePref(val) {
  try {
    localStorage.setItem(DEL_PRUNE_STORAGE_KEY, val ? "1" : "0");
  } catch (_) {}
}

function syncDeleteRunConfirmLabel() {
  const btn = $("delRunConfirm");
  if (_delRunOrphanCount > 0) {
    const prune = $("delRunPruneCache").checked;
    btn.textContent = prune
      ? `Delete Run + Cache (−${fmtBytes(_delRunOrphanBytes)})`
      : "Delete Run (Keep Cache)";
  } else {
    btn.textContent = "Delete Permanently";
  }
}

export function confirmDeleteRuns(names, orphanPreview = null) {
  return new Promise((resolve) => {
    _delRunResolve = resolve;
    const n = names.length;
    const oCount = Number((orphanPreview && orphanPreview.orphan_count) || 0);
    const oBytes = Number((orphanPreview && orphanPreview.orphan_bytes) || 0);
    const lCount = Number((orphanPreview && orphanPreview.latent_count) || 0);
    const iCount = Number((orphanPreview && orphanPreview.image_count) || 0);
    _delRunOrphanCount = oCount;
    _delRunOrphanBytes = oBytes;

    const note = oCount > 0
      ? "Removes the selected result JSON(s). Unreferenced shared cache files can be kept for reuse or deleted together below."
      : "Removes the selected result JSON(s) (shared cache files still referenced by other runs are preserved).";
    $("delRunMessage").innerHTML =
      `<strong>Permanently delete ${n} saved run${n === 1 ? "" : "s"}?</strong>` +
      `<div class="modal-note">${note}</div>`;
    $("delRunList").textContent = names.join("\n");

    const cacheWrap = $("delRunCacheWrap");
    if (oCount > 0) {
      cacheWrap.classList.remove("hidden");
      $("delRunPruneCache").checked = readDeletePrunePref();
      const parts = [];
      if (lCount > 0) parts.push(`${lCount} latent${lCount === 1 ? "" : "s"}`);
      if (iCount > 0) parts.push(`${iCount} image${iCount === 1 ? "" : "s"}`);
      const detail = parts.length ? parts.join(" + ") : `${oCount} file${oCount === 1 ? "" : "s"}`;
      $("delRunCacheInfo").textContent =
        `${detail} (${fmtBytes(oBytes)}) will no longer be referenced by any remaining run. ` +
        `Leave unchecked to keep them for faster re-runs (prune anytime in Compare Cache).`;
    } else {
      cacheWrap.classList.add("hidden");
      $("delRunPruneCache").checked = false;
    }
    syncDeleteRunConfirmLabel();
    $("deleteRunModal").classList.add("open");
  });
}

export function closeDeleteRunModal(confirmed) {
  const ok = Boolean(confirmed);
  const deleteOrphans = ok && _delRunOrphanCount > 0 && $("delRunPruneCache").checked;
  if (ok && _delRunOrphanCount > 0) {
    saveDeletePrunePref($("delRunPruneCache").checked);
  }
  $("deleteRunModal").classList.remove("open");
  if (_delRunResolve) {
    const fn = _delRunResolve;
    _delRunResolve = null;
    fn({ confirmed: ok, deleteOrphans });
  }
}

// ---------------------------------------------------------------------------
// Unsaved Edits Confirm Modal (Config / Prompts / Sample Spec)
// ---------------------------------------------------------------------------
let _usResolve = null;

export function confirmUnsavedAction(kindLabel, fileName) {
  return new Promise((resolve) => {
    _usResolve = resolve;
    $("usTitle").textContent = `Unsaved edits in ${kindLabel}`;
    $("usMessage").innerHTML =
      `<strong>${esc(fileName || kindLabel)}</strong> has unsaved edits in the editor.` +
      `<div class="modal-note">Choose <strong>Save &amp; Run</strong> to update the file on disk first, or <strong>Run Temporary</strong> to execute your current edits using an auto-deleted temporary file without changing the saved preset.</div>`;
    $("unsavedModal").classList.add("open");
  });
}

export function closeUnsavedModal(choice) {
  $("unsavedModal").classList.remove("open");
  if (_usResolve) { const fn = _usResolve; _usResolve = null; fn(choice || "cancel"); }
}

// ---------------------------------------------------------------------------
// Hessian Cache Manager Modal
// ---------------------------------------------------------------------------
let _hessFiles = [];
const _hessChecked = new Set();

function updateHessianActionButtons() {
  const n = _hessChecked.size;
  const total = _hessFiles.length;
  $("hessSelHint").textContent = `${n} of ${total} selected`;
  $("hessDeleteSel").disabled = n === 0;
  $("hessDeleteSel").textContent = n ? `Delete Selected (${n})` : "Delete Selected";
  $("hessClearAll").disabled = total === 0;
  $("hessSelectAll").checked = total > 0 && n === total;
  $("hessSelectAll").indeterminate = n > 0 && n < total;
}

function renderHessianList() {
  const box = $("hessList");
  if (!_hessFiles.length) {
    box.innerHTML = `<div class="empty-note center">No cached Hessian bundles found.</div>`;
    updateHessianActionButtons();
    return;
  }
  box.innerHTML = _hessFiles.map((f) => {
    const chk = _hessChecked.has(f.name) ? " checked" : "";
    const parts = [];
    if (f.model) parts.push(f.model);
    if (f.prompt_preset) parts.push(f.prompt_preset);
    if (f.n_prompts) parts.push(`${f.n_prompts}p`);
    if (f.steps) parts.push(`${f.steps}s`);
    if (f.cfg !== null && f.cfg !== undefined) parts.push(`cfg ${f.cfg}`);
    if (f.resolution) {
      const rStr = Array.isArray(f.resolution) ? f.resolution.join(",") : String(f.resolution);
      const rats = Array.isArray(f.aspect_ratios) && f.aspect_ratios.length && !(f.aspect_ratios.length === 1 && f.aspect_ratios[0] === "1:1")
        ? ` (${f.aspect_ratios.join(",")})` : "";
      parts.push(`${rStr}px${rats}`);
    }
    if (f.frames) parts.push(`${f.frames}f`);
    if (f.dtype) parts.push(f.dtype);
    if (f.hessian_block) parts.push(`block=${f.hessian_block}`);
    if (f.layers) parts.push(`${f.layers}L`);
    if (f.mtime) parts.push(f.mtime);
    const kindPill = f.is_awq
      ? `<span class="pill">awq</span>`
      : f.is_cumulative
        ? `<span class="pill cyan">cum</span>`
        : `<span class="pill">exact</span>`;
    const ovPill = f.is_overlay ? ` <span class="pill warn">overlay</span>` : "";
    return `<div class="hess-row">
      <input type="checkbox" data-hess-chk="${esc(f.name)}"${chk}>
      <div class="hess-info">
        <div class="flex-row row-wrap">
          <span class="hess-name">${esc(f.name)}</span>
          ${kindPill}${ovPill}
        </div>
        <div class="hess-meta">${esc(parts.join(" · ") || "safetensors bundle")}</div>
      </div>
      <div class="hess-size">${esc(fmtBytes(f.size_bytes))}</div>
    </div>`;
  }).join("");
  box.querySelectorAll("[data-hess-chk]").forEach((cb) => {
    cb.addEventListener("change", () => {
      if (cb.checked) _hessChecked.add(cb.dataset.hessChk);
      else _hessChecked.delete(cb.dataset.hessChk);
      updateHessianActionButtons();
    });
  });
  updateHessianActionButtons();
}

export async function refreshHessianModal() {
  try {
    const data = await api.listHessians();
    _hessFiles = data.files || [];
    const valid = new Set(_hessFiles.map((f) => f.name));
    for (const k of [..._hessChecked]) if (!valid.has(k)) _hessChecked.delete(k);
    $("hessDirPath").textContent = data.dir || "";
    $("hessSummaryPill").textContent = `${data.count || 0} file${data.count === 1 ? "" : "s"} · ${fmtBytes(data.total_bytes)}`;
    renderHessianList();
    await hooks.refreshHessiansBadge(data);
    await hooks.checkHessianCache({ immediate: true });
  } catch (err) {
    showErrorModal({ title: "Failed to read Hessian cache", errors: [err.message] });
  }
}

export async function openHessianModal() {
  _hessChecked.clear();
  $("hessianModal").classList.add("open");
  await refreshHessianModal();
}

export function closeHessianModal() {
  $("hessianModal").classList.remove("open");
}

// ---------------------------------------------------------------------------
// Compare Cache Manager Modal
// ---------------------------------------------------------------------------
let _ccModels = [];
let _ccUnusedFiles = 0;
let _ccUnusedBytes = 0;
const _ccChecked = new Set();

function updateCompareCacheActionButtons() {
  const n = _ccChecked.size;
  const total = _ccModels.length;
  $("cmpCacheSelHint").textContent = `${n} of ${total} selected`;
  $("cmpCacheDeleteSel").disabled = n === 0;
  $("cmpCacheDeleteSel").textContent = n ? `Delete Selected (${n})` : "Delete Selected";
  $("cmpCachePruneUnused").disabled = _ccUnusedFiles === 0;
  $("cmpCachePruneUnused").textContent = _ccUnusedFiles > 0
    ? `Prune Unused (${fmtBytes(_ccUnusedBytes)})`
    : "Prune Unused";
  $("cmpCacheSelectAll").checked = total > 0 && n === total;
  $("cmpCacheSelectAll").indeterminate = n > 0 && n < total;
}

function renderCompareCacheList() {
  const box = $("cmpCacheList");
  if (!_ccModels.length) {
    box.innerHTML = `<div class="empty-note center">No cached comparison models found.</div>`;
    updateCompareCacheActionButtons();
    return;
  }
  box.innerHTML = _ccModels.map((m) => {
    const chk = _ccChecked.has(m.sha16) ? " checked" : "";
    const refPill = m.ref_count > 0
      ? `<span class="pill accent" title="${esc((m.ref_runs || []).join("\n"))}">used by ${m.ref_count} run${m.ref_count === 1 ? "" : "s"}</span>`
      : `<span class="pill ok">unused · reusable</span>`;
    const unusedPill = (m.ref_count > 0 && m.unused_files > 0)
      ? `<span class="pill warn">+${esc(fmtBytes(m.unused_bytes))} unused</span>`
      : "";
    const parts = [
      `${m.latent_count || 0} latent${m.latent_count === 1 ? "" : "s"} (${fmtBytes(m.latent_bytes)})`,
      `${m.image_count || 0} image${m.image_count === 1 ? "" : "s"} (${fmtBytes(m.image_bytes)})`,
    ];
    if (m.mtime) parts.push(m.mtime);
    return `<div class="hess-row">
      <input type="checkbox" data-cc-chk="${esc(m.sha16)}"${chk}>
      <div class="hess-info">
        <div class="flex-row row-wrap">
          <span class="hess-name">${esc(m.name)}</span>
          <span class="pill">${esc(m.sha16)}</span>
          ${refPill}${unusedPill}
        </div>
        <div class="hess-meta">${esc(parts.join(" · "))}</div>
      </div>
      <div class="hess-size">${esc(fmtBytes(m.total_bytes))}</div>
    </div>`;
  }).join("");
  box.querySelectorAll("[data-cc-chk]").forEach((cb) => {
    cb.addEventListener("change", () => {
      if (cb.checked) _ccChecked.add(cb.dataset.ccChk);
      else _ccChecked.delete(cb.dataset.ccChk);
      updateCompareCacheActionButtons();
    });
  });
  updateCompareCacheActionButtons();
}

export async function refreshCompareCacheModal() {
  try {
    const data = await api.listCompareCache();
    _ccModels = data.models || [];
    _ccUnusedFiles = Number(data.unused_files || 0);
    _ccUnusedBytes = Number(data.unused_bytes || 0);
    const valid = new Set(_ccModels.map((m) => m.sha16));
    for (const k of [..._ccChecked]) if (!valid.has(k)) _ccChecked.delete(k);
    $("cmpCacheDirPath").textContent = data.dir || "";
    const unusedStr = _ccUnusedFiles > 0 ? ` · ${fmtBytes(_ccUnusedBytes)} unused` : "";
    $("cmpCacheSummaryPill").textContent =
      `${data.count || 0} model${data.count === 1 ? "" : "s"} · ${fmtBytes(data.total_bytes)}${unusedStr}`;
    renderCompareCacheList();
    await hooks.refreshCompareCacheBadge(data);
  } catch (err) {
    showErrorModal({ title: "Failed to read compare cache", errors: [err.message] });
  }
}

export async function openCompareCacheModal() {
  _ccChecked.clear();
  $("compareCacheModal").classList.add("open");
  await refreshCompareCacheModal();
}

export function closeCompareCacheModal() {
  $("compareCacheModal").classList.remove("open");
}

// ---------------------------------------------------------------------------
// Markdown Copy Fallback Modal
// ---------------------------------------------------------------------------
export function openMarkdownFallbackModal(mdText) {
  $("mdCopyArea").value = mdText;
  $("mdCopyModal").classList.add("open");
  requestAnimationFrame(() => {
    $("mdCopyArea").focus();
    $("mdCopyArea").select();
  });
}

export function closeMarkdownFallbackModal() {
  $("mdCopyModal").classList.remove("open");
}

export function isAnyModalOpen() {
  return [
    "errorModal", "overwriteModal", "patchConfirmModal", "deleteRunModal",
    "unsavedModal", "hessianModal", "compareCacheModal", "autoPlanModal", "mdCopyModal",
  ].some((id) => $(id)?.classList.contains("open"));
}

// ---------------------------------------------------------------------------
/**
 * Close a modal on backdrop click ONLY when the press (`pointerdown`) also started
 * directly on the backdrop — prevents drag-selecting text inside inputs/textareas
 * and releasing outside the modal from accidentally dismissing it.
 */
export function bindBackdropClose(modalEl, onClose) {
  if (!modalEl) return;
  let pressedBackdrop = false;
  modalEl.addEventListener("pointerdown", (e) => {
    pressedBackdrop = e.target === modalEl;
  });
  modalEl.addEventListener("click", (e) => {
    if (pressedBackdrop && e.target === modalEl) onClose();
    pressedBackdrop = false;
  });
}

// Init all modal listeners
// ---------------------------------------------------------------------------
export function initModals() {
  // Error modal
  $("modalCloseX").addEventListener("click", closeErrorModal);
  $("modalOk").addEventListener("click", closeErrorModal);
  bindBackdropClose($("errorModal"), closeErrorModal);
  const canCopy = Boolean(navigator.clipboard && window.isSecureContext);
  $("modalCopy").classList.toggle("hidden", !canCopy);
  if (canCopy) {
    $("modalCopy").addEventListener("click", async () => {
      const text = [
        $("modalTitle").textContent,
        $("modalErrors").innerText,
        $("modalCmdWrap").classList.contains("hidden") ? "" : "CMD: " + $("modalCmd").textContent,
        $("modalDetailWrap").classList.contains("hidden") ? "" : "\n" + $("modalDetail").textContent,
      ].filter(Boolean).join("\n");
      try {
        await navigator.clipboard.writeText(text);
        const orig = $("modalCopy").textContent;
        $("modalCopy").textContent = "Copied!";
        setTimeout(() => { $("modalCopy").textContent = orig; }, 1200);
      } catch (_) {}
    });
  }

  // Overwrite modal
  $("owCancel").addEventListener("click", () => closeOverwriteModal("cancel"));
  $("owCloseX").addEventListener("click", () => closeOverwriteModal("cancel"));
  $("owRename").addEventListener("click", () => closeOverwriteModal("rename"));
  $("owConfirm").addEventListener("click", () => closeOverwriteModal("overwrite"));
  bindBackdropClose($("overwriteModal"), () => closeOverwriteModal("cancel"));

  // Delete runs modal
  $("delRunCancel").addEventListener("click", () => closeDeleteRunModal(false));
  $("delRunCloseX").addEventListener("click", () => closeDeleteRunModal(false));
  $("delRunConfirm").addEventListener("click", () => closeDeleteRunModal(true));
  $("delRunPruneCache").addEventListener("change", () => {
    saveDeletePrunePref($("delRunPruneCache").checked);
    syncDeleteRunConfirmLabel();
  });
  bindBackdropClose($("deleteRunModal"), () => closeDeleteRunModal(false));

  // Unsaved edits modal
  $("usCancel").addEventListener("click", () => closeUnsavedModal("cancel"));
  $("usCloseX").addEventListener("click", () => closeUnsavedModal("cancel"));
  $("usRunTemp").addEventListener("click", () => closeUnsavedModal("temp"));
  $("usSaveAndRun").addEventListener("click", () => closeUnsavedModal("save"));
  bindBackdropClose($("unsavedModal"), () => closeUnsavedModal("cancel"));

  // Hessian cache modal
  $("hessCloseX").addEventListener("click", closeHessianModal);
  $("hessDone").addEventListener("click", closeHessianModal);
  $("hessRefresh").addEventListener("click", refreshHessianModal);
  bindBackdropClose($("hessianModal"), closeHessianModal);
  $("hessSelectAll").addEventListener("change", () => {
    _hessChecked.clear();
    if ($("hessSelectAll").checked) {
      for (const f of _hessFiles) _hessChecked.add(f.name);
    }
    renderHessianList();
  });
  $("hessDeleteSel").addEventListener("click", async () => {
    const names = [..._hessChecked];
    if (!names.length) return;
    if (!window.confirm(`Permanently delete ${names.length} Hessian bundle(s)?`)) return;
    $("hessDeleteSel").disabled = true;
    $("hessClearAll").disabled = true;
    try {
      const res = await api.deleteHessians({ names });
      if (res.errors && res.errors.length) {
        showErrorModal({ title: "Some Hessian bundles could not be deleted", errors: res.errors });
      }
      await refreshHessianModal();
    } catch (err) {
      showErrorModal({ title: "Delete Hessian bundles failed", errors: [err.message] });
    } finally {
      updateHessianActionButtons();
    }
  });
  $("hessClearAll").addEventListener("click", async () => {
    if (!_hessFiles.length) return;
    if (!window.confirm(`Clear ALL ${_hessFiles.length} Hessian bundle(s) from cache?`)) return;
    $("hessDeleteSel").disabled = true;
    $("hessClearAll").disabled = true;
    try {
      const res = await api.deleteHessians({ all: true });
      if (res.errors && res.errors.length) {
        showErrorModal({ title: "Some Hessian bundles could not be cleared", errors: res.errors });
      }
      await refreshHessianModal();
    } catch (err) {
      showErrorModal({ title: "Clear Hessian cache failed", errors: [err.message] });
    } finally {
      updateHessianActionButtons();
    }
  });

  // Compare cache modal
  $("cmpCacheCloseX").addEventListener("click", closeCompareCacheModal);
  $("cmpCacheDone").addEventListener("click", closeCompareCacheModal);
  $("cmpCacheRefresh").addEventListener("click", refreshCompareCacheModal);
  bindBackdropClose($("compareCacheModal"), closeCompareCacheModal);
  $("cmpCacheSelectAll").addEventListener("change", () => {
    _ccChecked.clear();
    if ($("cmpCacheSelectAll").checked) {
      for (const m of _ccModels) _ccChecked.add(m.sha16);
    }
    renderCompareCacheList();
  });
  $("cmpCachePruneUnused").addEventListener("click", async () => {
    if (_ccUnusedFiles === 0) return;
    if (!window.confirm(`Delete ${_ccUnusedFiles} unreferenced cache file(s) (${fmtBytes(_ccUnusedBytes)})? Files used by saved runs are kept.`)) return;
    $("cmpCacheDeleteSel").disabled = true;
    $("cmpCachePruneUnused").disabled = true;
    try {
      const res = await api.deleteCompareCache({ pruneUnused: true });
      if (res.errors && res.errors.length) {
        showErrorModal({ title: "Some cache files could not be pruned", errors: res.errors });
      }
      await refreshCompareCacheModal();
    } catch (err) {
      showErrorModal({ title: "Prune compare cache failed", errors: [err.message] });
    } finally {
      updateCompareCacheActionButtons();
    }
  });
  $("cmpCacheDeleteSel").addEventListener("click", async () => {
    const shas = [..._ccChecked];
    if (!shas.length) return;
    const inUse = _ccModels.filter((m) => shas.includes(m.sha16) && m.ref_count > 0);
    const warn = inUse.length
      ? `\n\nWARNING: ${inUse.length} selected model(s) are still referenced by saved runs — deleting them will remove their thumbnails/images from Results & Visual!`
      : "";
    if (!window.confirm(`Permanently delete cached data for ${shas.length} model(s)?${warn}`)) return;
    $("cmpCacheDeleteSel").disabled = true;
    $("cmpCachePruneUnused").disabled = true;
    try {
      const res = await api.deleteCompareCache({ shas });
      if (res.errors && res.errors.length) {
        showErrorModal({ title: "Some cached models could not be deleted", errors: res.errors });
      }
      await refreshCompareCacheModal();
    } catch (err) {
      showErrorModal({ title: "Delete compare cache failed", errors: [err.message] });
    } finally {
      updateCompareCacheActionButtons();
    }
  });

  // Patch save confirm modal
  $("pcCloseX")?.addEventListener("click", () => closePatchConfirmModal(false));
  $("pcCancel")?.addEventListener("click", () => closePatchConfirmModal(false));
  $("pcConfirm")?.addEventListener("click", () => closePatchConfirmModal(true));
  bindBackdropClose($("patchConfirmModal"), () => closePatchConfirmModal(false));

  // Markdown copy fallback modal
  $("mdCopyCloseX").addEventListener("click", closeMarkdownFallbackModal);
  $("mdCopyOk").addEventListener("click", closeMarkdownFallbackModal);
  bindBackdropClose($("mdCopyModal"), closeMarkdownFallbackModal);

  // Global Escape dismissal — dismiss topmost modal layer first so closing
  // an error/confirm dialog does not simultaneously dismiss a feature modal underneath.
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    if ($("errorModal")?.classList.contains("open")) {
      closeErrorModal();
      e.stopImmediatePropagation();
      return;
    }
    const confirms = [
      ["overwriteModal", () => closeOverwriteModal("cancel")],
      ["patchConfirmModal", () => closePatchConfirmModal(false)],
      ["deleteRunModal", () => closeDeleteRunModal(false)],
      ["unsavedModal", () => closeUnsavedModal("cancel")],
    ];
    for (const [id, closeFn] of confirms) {
      if ($(id)?.classList.contains("open")) {
        closeFn();
        e.stopImmediatePropagation();
        return;
      }
    }
    closeHessianModal();
    closeCompareCacheModal();
    closeMarkdownFallbackModal();
  });
}
