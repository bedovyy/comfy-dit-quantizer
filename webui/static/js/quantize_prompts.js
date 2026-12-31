/**
 * Calibration Prompts preset manager (`prompts/*.txt` & `user/prompts/*.txt`):
 * selection, line counting, loading, and copy-on-write Save / Save As / Rename / Delete.
 */
import { api } from "../api.js";
import {
  $, appendLog, fillGroupedAssetSelect, isUserAsset, state, stripUserPrefix,
} from "./state.js";
import { showErrorModal } from "./modals.js";

export function countPromptLines(text) {
  return String(text || "").split(/\r?\n/).filter((ln) => ln.trim() && !ln.trim().startsWith("#")).length;
}

export function resolveSelectedPromptName() {
  const raw = (state.cfgObj && state.cfgObj.calibration && state.cfgObj.calibration.prompts) || "";
  const trimmed = String(raw).trim().replace(/\\/g, "/");
  if (!trimmed) {
    const def = state.prompts.find((p) => p.name === "default-64.txt") || state.prompts[0];
    return def ? def.name : "default-64.txt";
  }
  let norm = trimmed;
  if (norm.startsWith("user/prompts/")) norm = "user/" + norm.slice("user/prompts/".length);
  else if (norm.startsWith("prompts/")) norm = norm.slice("prompts/".length);
  const match = state.prompts.find((p) => p.name === norm || p.path === trimmed);
  return match ? match.name : norm;
}

export function updatePromptActionButtons() {
  const cur = state.activePromptFile || $("qPromptPreset").value || "";
  const isUser = isUserAsset(cur);
  const saveBtn = $("savePrompt");
  if (saveBtn) {
    saveBtn.textContent = isUser ? "Save" : "Save to user/";
    saveBtn.title = isUser
      ? "Save changes to this user prompt file"
      : "Copy-on-write: saves a copy under user/prompts/ without modifying the built-in preset";
  }
  if ($("renamePrompt")) {
    $("renamePrompt").disabled = !isUser;
    $("renamePrompt").title = isUser ? "Rename this user prompt file" : "Built-in presets are read-only";
  }
  if ($("deletePrompt")) {
    $("deletePrompt").disabled = !isUser;
    $("deletePrompt").title = isUser ? "Delete this user prompt file" : "Built-in presets are read-only";
  }
}

export function renderPromptPresetSelect() {
  const sel = $("qPromptPreset");
  const cur = resolveSelectedPromptName();
  fillGroupedAssetSelect(sel, state.prompts || [], {
    preserveValue: false,
    labelFn: (val, p) => {
      const base = stripUserPrefix(val);
      const tag = val === "default-64.txt" ? " · default" : "";
      return `${base} (${p.count}${tag})`;
    },
  });
  const seen = new Set([...sel.options].map((o) => o.value));
  if (cur && !seen.has(cur)) {
    const custom = document.createElement("option");
    custom.value = cur;
    custom.textContent = `${cur} (custom)`;
    sel.appendChild(custom);
  }
  if (cur) sel.value = cur;
  const item = state.prompts.find((p) => p.name === sel.value);
  $("qPromptMeta").textContent = item
    ? `${item.count} prompts${item.name === "default-64.txt" ? " (default)" : (isUserAsset(item.name) ? " · user" : "")}`
    : "custom file";
  const ro = $("cfgPromptsReadout");
  if (ro) ro.textContent = sel.value || "default-64.txt";
  updatePromptActionButtons();
}

export async function loadPromptPreset(name) {
  if (!name) return;
  let clean = String(name).replace(/\\/g, "/");
  if (clean.startsWith("user/prompts/")) clean = "user/" + clean.slice("user/prompts/".length);
  else if (clean.startsWith("prompts/")) clean = clean.slice("prompts/".length);
  state.activePromptFile = clean;
  $("promptFilePill").textContent = clean;
  updatePromptActionButtons();
  const isKnown = state.prompts.some((p) => p.name === clean);
  if (!isKnown) {
    $("promptText").value = `# External prompt file: ${name}\n# Edit on disk or click Save As to create a copy under user/prompts/.`;
    state.promptDirty = false;
    $("promptDirtyHint").textContent = "";
    $("promptCountPill").textContent = "ext";
    return;
  }
  try {
    const text = await api.getPrompt(clean);
    $("promptText").value = text;
    state.promptDirty = false;
    $("promptDirtyHint").textContent = "";
    $("promptCountPill").textContent = String(countPromptLines(text));
  } catch (err) {
    $("promptText").value = `# Failed to load ${clean}: ${err.message}`;
    $("promptCountPill").textContent = "0";
  }
}

export function initPromptEvents({
  onCommitCfg,
  onUpdateUI,
  onAfterSavePrompt,
}) {
  const persistPrompt = async (targetName, btn, { defaultBtnLabel = null, title = "Save prompt preset failed", afterSave = false } = {}) => {
    btn.disabled = true;
    btn.textContent = "Saving…";
    try {
      const res = await api.savePrompt(targetName, $("promptText").value);
      state.promptDirty = false;
      $("promptDirtyHint").textContent = "saved";
      state.prompts = await api.listFiles("prompts");
      state.activePromptFile = res.name;
      $("promptFilePill").textContent = res.name;
      if (state.cfgObj) {
        if (!state.cfgObj.calibration || typeof state.cfgObj.calibration !== "object") state.cfgObj.calibration = {};
        state.cfgObj.calibration.prompts = res.path;
        onCommitCfg({ rerenderGui: false });
      }
      renderPromptPresetSelect();
      appendLog("quantize", `saved ${res.path} (${res.count} prompts)`, "ok");
      if (afterSave && onAfterSavePrompt) await onAfterSavePrompt();
    } catch (err) {
      showErrorModal({ title, errors: [err.message] });
    } finally {
      btn.disabled = false;
      if (defaultBtnLabel) btn.textContent = defaultBtnLabel;
      onUpdateUI();
    }
  };

  $("qPromptPreset").addEventListener("change", async () => {
    const picked = $("qPromptPreset").value;
    if (state.cfgObj) {
      if (!state.cfgObj.calibration || typeof state.cfgObj.calibration !== "object") {
        state.cfgObj.calibration = {};
      }
      if (picked === "default-64.txt" || !picked) {
        delete state.cfgObj.calibration.prompts;
      } else {
        const found = state.prompts.find((p) => p.name === picked);
        state.cfgObj.calibration.prompts = found ? found.path : picked;
      }
      onCommitCfg({ rerenderGui: false });
    }
    renderPromptPresetSelect();
    await loadPromptPreset(picked);
    onUpdateUI();
  });

  $("promptText").addEventListener("input", () => {
    state.promptDirty = true;
    $("promptDirtyHint").textContent = "• unsaved";
    $("promptCountPill").textContent = String(countPromptLines($("promptText").value));
    onUpdateUI();
  });

  $("reloadPrompt").addEventListener("click", async () => {
    await loadPromptPreset(state.activePromptFile);
    onUpdateUI();
  });

  $("savePrompt").addEventListener("click", () => {
    persistPrompt(state.activePromptFile || "default-64.txt", $("savePrompt"), { afterSave: true });
  });

  $("saveAsPrompt").addEventListener("click", () => {
    const suggested = stripUserPrefix(state.activePromptFile || "custom-64.txt");
    const name = window.prompt("Save calibration prompt preset under user/prompts/ as (.txt):", suggested);
    if (!name) return;
    persistPrompt(name.trim(), $("saveAsPrompt"), {
      defaultBtnLabel: "Save As",
      title: "Save As prompt preset failed",
    });
  });

  $("renamePrompt").addEventListener("click", async () => {
    const cur = state.activePromptFile || "";
    if (!isUserAsset(cur)) return;
    const next = window.prompt("Rename user prompt file to (.txt):", stripUserPrefix(cur));
    if (!next || next.trim() === stripUserPrefix(cur)) return;
    $("renamePrompt").disabled = true;
    try {
      const res = await api.renameUserFile("prompts", cur, next.trim());
      state.prompts = await api.listFiles("prompts");
      state.activePromptFile = res.name;
      $("promptFilePill").textContent = res.name;
      if (state.cfgObj && state.cfgObj.calibration) {
        state.cfgObj.calibration.prompts = res.path;
        onCommitCfg({ rerenderGui: false });
      }
      renderPromptPresetSelect();
      appendLog("quantize", `renamed ${res.old_name} -> ${res.name}`, "ok");
    } catch (err) {
      showErrorModal({ title: "Rename prompt failed", errors: [err.message] });
    } finally {
      onUpdateUI();
    }
  });

  $("deletePrompt").addEventListener("click", async () => {
    const cur = state.activePromptFile || "";
    if (!isUserAsset(cur)) return;
    if (!window.confirm(`Delete user prompt file '${cur}'?`)) return;
    $("deletePrompt").disabled = true;
    try {
      await api.deleteUserFile("prompts", cur);
      state.prompts = await api.listFiles("prompts");
      const fallback = stripUserPrefix(cur);
      const nextName = state.prompts.some((p) => p.name === fallback)
        ? fallback
        : (state.prompts.find((p) => p.name === "default-64.txt")?.name || state.prompts[0]?.name || "");
      if (state.cfgObj && state.cfgObj.calibration) {
        if (!nextName || nextName === "default-64.txt") delete state.cfgObj.calibration.prompts;
        else {
          const item = state.prompts.find((p) => p.name === nextName);
          state.cfgObj.calibration.prompts = item ? item.path : nextName;
        }
        onCommitCfg({ rerenderGui: false });
      }
      renderPromptPresetSelect();
      await loadPromptPreset(nextName);
      appendLog("quantize", `deleted ${cur}`, "ok");
    } catch (err) {
      showErrorModal({ title: "Delete prompt failed", errors: [err.message] });
    } finally {
      onUpdateUI();
    }
  });
}
