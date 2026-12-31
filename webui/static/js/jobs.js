/**
 * Live job telemetry, SSE streaming handlers, cancel, and page-reload reconnect.
 */
import { api } from "../api.js";
import { $, appendLog, esc, fmtDur, hooks, state } from "./state.js";
import { showErrorModal } from "./modals.js";

const PHASE_LABELS = {
  prompts: ["calibrating prompts", "violet"],
  input_scale: ["calibrating input_scale", "violet"],
  awq: ["calibrating AWQ", "violet"],
  blocks: ["sequential PTQ", "violet"],
  quantize: ["quantizing weights", "accent"],
  samples: ["sampling latents", "cyan"],
  pixels: ["scoring pixels (GPU)", "violet"],
  images: ["saving images", "accent"],
  compare_weights: ["scoring weights", "cyan"],
  patch: ["patching checkpoint", "accent"],
  plan: ["auto-planning", "cyan"],
};

export function setGlobalRunning(on, kind = null) {
  state.running = on;
  state.runningKind = on ? kind : null;
  $("globalDot").classList.toggle("busy", on);
  const statusText = on ? `${kind} running…` : "idle";
  $("globalStatus").textContent = statusText;
  const stEl = $("sidebarStatus");
  if (stEl) stEl.title = `Status: ${statusText}`;
  const qLive = on && (kind === "quantize" || kind === "plan");
  $("badgeQuantize").classList.toggle("hidden", !qLive);
  $("badgeQuantize").classList.toggle("live", qLive);
  $("badgeCompare").classList.toggle("hidden", !(on && kind === "compare"));
  $("badgeCompare").classList.toggle("live", on && kind === "compare");
  const badgeIns = $("badgeInspector");
  if (badgeIns) {
    badgeIns.classList.toggle("hidden", !(on && kind === "weight-compare"));
    badgeIns.classList.toggle("live", on && kind === "weight-compare");
  }
  const badgePatch = $("badgePatch");
  if (badgePatch) {
    badgePatch.classList.toggle("hidden", !(on && kind === "patch"));
    badgePatch.classList.toggle("live", on && kind === "patch");
  }
  $("cancel").disabled = !on;
  $("cmpCancel").disabled = !on;
  const insCancel = $("insCancel");
  if (insCancel) insCancel.disabled = !on;
  const patchCancel = $("patchCancel");
  if (patchCancel) patchCancel.disabled = !on;
  const planCancel = $("planCancelBtn");
  if (planCancel) planCancel.disabled = !(on && kind === "plan");
  $("config").disabled = on;
  const cfgFilter = $("cfgFilter");
  if (cfgFilter) cfgFilter.disabled = on;
  hooks.updateQuantizeUI();
  hooks.updateCompareUI();
  hooks.updateInspectorUI();
  hooks.updatePatchUI();
  hooks.updatePlanUI();
}

function startElapsedTimer(elId, initialSec = 0) {
  const start = performance.now() - Math.max(0, Number(initialSec) || 0) * 1000;
  const render = () => {
    const el = $(elId);
    if (el) el.textContent = fmtDur((performance.now() - start) / 1000);
  };
  render();
  const id = setInterval(render, 500);
  return () => {
    clearInterval(id);
    render();
  };
}

export function updateProgressUI(prefix, p) {
  const pillEl = $(prefix + "PhasePill");
  const lblEl = $(prefix + "ProgLabel");
  const pctEl = $(prefix + "Pct");
  const cntEl = $(prefix + "Count");
  const etaEl = $(prefix + "Eta");
  const fillEl = prefix === "q" ? $("progfill") : prefix === "cmp" ? $("cmpProgFill") : $(prefix + "ProgFill");
  const subWrap = $(prefix + "SubWrap");
  const subFill = $(prefix + "SubFill");

  const [phaseText, pillCls] = PHASE_LABELS[p.phase] || [p.phase || "running", "accent"];
  pillEl.textContent = phaseText;
  pillEl.className = "pill " + pillCls;
  lblEl.textContent = p.label || phaseText;

  const pct = Math.max(0, Math.min(100, Number(p.pct || 0)));
  pctEl.textContent = `${pct.toFixed(pct < 10 && pct > 0 ? 1 : 0)}%`;
  cntEl.textContent = `${p.i ?? 0}/${p.n ?? 0}`;
  fillEl.style.width = `${pct}%`;
  fillEl.className = "progfill" + (pillCls === "violet" ? " cal" : "");

  // Elapsed is owned exclusively by the monotonic job timer (startElapsedTimer);
  // p.elapsed_s is phase-local and only shown as context on ETA's tooltip.
  etaEl.textContent = p.eta_s !== null && p.eta_s !== undefined ? fmtDur(p.eta_s) : "–";
  etaEl.title = (p.elapsed_s !== null && p.elapsed_s !== undefined)
    ? `Estimated remaining for current phase (phase elapsed: ${fmtDur(p.elapsed_s)})`
    : "";

  if (p.steps && p.steps > 1 && p.step !== null && p.step !== undefined) {
    if (subWrap) {
      subWrap.classList.remove("hidden");
      subFill.style.width = `${Math.min(100, Math.round((100 * p.step) / p.steps))}%`;
    }
  } else if (subWrap) {
    subWrap.classList.add("hidden");
  }
}

export function extractBuildKpis(line, kpis) {
  const sqnr = /mean_sqnr[=:\s]+([\d.]+)/i.exec(line) || /sqnr\s+([\d.]+)\s*dB/i.exec(line);
  if (sqnr) kpis["Mean SQNR"] = `${Number(sqnr[1]).toFixed(2)} dB`;
  const werr = /mean_w_err[=:\s]+([\d.]+%?)/i.exec(line) || /w_err\s+([\d.]+%)/i.exec(line);
  if (werr) kpis["Mean w_err"] = werr[1];
  const vram = /peak\s+vram[:=\s]+([\d.]+\s*[GM]i?B)/i.exec(line);
  if (vram) kpis["Peak VRAM"] = vram[1];
  const ram = /peak\s+ram[:=\s]+([\d.]+\s*[GM]i?B)/i.exec(line);
  if (ram) kpis["Peak RAM"] = ram[1];
  const saved = /wrote\s+.+\(([\d.]+\s*[GM]i?B)\)/i.exec(line);
  if (saved) kpis["Output Size"] = saved[1];
}

export function renderKpis(kpis) {
  const keys = Object.keys(kpis);
  const box = $("qKpis");
  if (!keys.length) { box.classList.add("hidden"); return; }
  box.classList.remove("hidden");
  box.innerHTML = keys
    .map((k) => `<div class="kpi"><span class="k">${esc(k)}</span><span class="v">${esc(kpis[k])}</span></div>`)
    .join("");
}

export function resetQuantizeOutput(phaseText = "idle", label = "Waiting for run") {
  $("qDoneBanner").classList.add("hidden");
  $("qPhasePill").textContent = phaseText;
  $("qPhasePill").className = "pill accent";
  $("qProgLabel").textContent = label;
  $("qPct").textContent = "0%";
  $("qCount").textContent = "0/0";
  $("qElapsed").textContent = "0.0s";
  $("qEta").textContent = "–";
  $("qEta").title = "";
  $("progfill").style.width = "0%";
  $("progfill").className = "progfill";
  $("qSubWrap").classList.add("hidden");
  renderKpis({});
  $("console").innerHTML = "";
}

export function resetCompareOutput() {
  $("cmpDoneBanner").classList.add("hidden");
  $("cmpPhasePill").textContent = "starting";
  $("cmpPhasePill").className = "pill cyan";
  $("cmpProgLabel").textContent = "Loading ComfyUI & models…";
  $("cmpPct").textContent = "0%";
  $("cmpCount").textContent = "0/0";
  $("cmpElapsed").textContent = "0.0s";
  $("cmpEta").textContent = "–";
  $("cmpEta").title = "";
  $("cmpProgFill").style.width = "0%";
  $("cmpProgFill").className = "progfill";
  $("cmpSubWrap").classList.add("hidden");
  $("cmpConsole").innerHTML = "";
}

function makeQuantizeHandlers(kpis, { srcPath = "", dstInfo = null, dstNorm = "", flags = {} } = {}) {
  return {
    onCmd: ({ argv }) => {
      state.lastRunCmd = (argv || []).join(" ");
      $("cmdpreview").textContent = state.lastRunCmd;
    },
    onProgress: (p) => updateProgressUI("q", p),
    onLog: (line, replace = false) => {
      appendLog("quantize", line, "", { replace });
      if (replace && state.lastLogTail.length) state.lastLogTail[state.lastLogTail.length - 1] = line;
      else {
        state.lastLogTail.push(line);
        if (state.lastLogTail.length > 40) state.lastLogTail.shift();
      }
      extractBuildKpis(line, kpis);
      renderKpis(kpis);
    },
    onDone: async ({ exit_code, dst }) => {
      const ok = exit_code === 0;
      $("qPhasePill").textContent = ok ? "completed" : `failed (${exit_code})`;
      $("qPhasePill").className = "pill " + (ok ? "ok" : "err");
      $("progfill").style.width = ok ? "100%" : $("progfill").style.width;
      $("progfill").className = "progfill " + (ok ? "ok" : "err");
      $("qEta").textContent = ok ? "0.0s" : "–";
      $("qEta").title = "";
      $("qSubWrap").classList.add("hidden");
      appendLog("quantize", `── exited with code ${exit_code}`, ok ? "ok" : "err");
      if (ok) {
        await Promise.all([
          hooks.loadModels({ refresh: true }),
          hooks.refreshHessiansBadge(),
          hooks.refreshModelAssets(),
          hooks.checkHessianCache({ immediate: true }),
        ]);
        const shownDst = (dstInfo && dstInfo.normalized) || dstNorm || dst || "";
        if (!flags.test && !flags.calibrate_only && shownDst) {
          const resolvedPath = (dstInfo && dstInfo.path) || (state.models.find((m) => m.name === shownDst)?.path) || "";
          state.qLastBuild = { src: srcPath, dstPath: resolvedPath };
          $("qDoneText").textContent = `✓ Saved ${shownDst}`;
          $("qGoCompareBtn").classList.toggle("hidden", !(state.env && state.env.comfyui && resolvedPath));
          $("qDoneBanner").classList.remove("hidden");
        }
      } else {
        const errLines = state.lastLogTail.filter((l) => /^error:|Error:|Traceback/i.test(l));
        showErrorModal({
          title: "Quantization failed",
          code: exit_code,
          errors: errLines.length ? errLines.slice(-6) : [`CLI exited with status ${exit_code}`],
          cmd: state.lastRunCmd,
          detail: state.lastLogTail.join("\n"),
        });
      }
    },
  };
}

function makeCompareHandlers() {
  return {
    onCmd: ({ argv }) => {
      state.lastRunCmd = (argv || []).join(" ");
      $("cmpCmdPreview").textContent = state.lastRunCmd;
    },
    onMeta: ({ run }) => {
      if (run) state.cmpLastFinishedRun = run;
    },
    onProgress: (p) => updateProgressUI("cmp", p),
    onLog: (line, replace = false) => {
      appendLog("compare", line, "", { replace });
      if (replace && state.lastLogTail.length) state.lastLogTail[state.lastLogTail.length - 1] = line;
      else {
        state.lastLogTail.push(line);
        if (state.lastLogTail.length > 40) state.lastLogTail.shift();
      }
    },
    onDone: async ({ exit_code, run }) => {
      const ok = exit_code === 0;
      const runName = run || state.cmpLastFinishedRun;
      $("cmpPhasePill").textContent = ok ? "completed" : `failed (${exit_code})`;
      $("cmpPhasePill").className = "pill " + (ok ? "ok" : "err");
      $("cmpProgFill").style.width = ok ? "100%" : $("cmpProgFill").style.width;
      $("cmpProgFill").className = "progfill " + (ok ? "ok" : "err");
      $("cmpEta").textContent = ok ? "0.0s" : "–";
      $("cmpEta").title = "";
      $("cmpSubWrap").classList.add("hidden");
      appendLog("compare", `── exited with code ${exit_code}`, ok ? "ok" : "err");
      if (ok) {
        await Promise.all([
          hooks.loadCompareRuns({ clearCache: true }),
          hooks.refreshCompareCacheBadge(),
          hooks.refreshModelAssets(),
        ]);
        if (runName) {
          state.cmpLastFinishedRun = runName;
          $("cmpDoneText").textContent = `✓ Finished run: ${runName}`;
          $("cmpDoneBanner").classList.remove("hidden");
        }
      } else {
        const errLines = state.lastLogTail.filter((l) => /^error:|Error:|Traceback/i.test(l));
        showErrorModal({
          title: "Model comparison failed",
          code: exit_code,
          errors: errLines.length ? errLines.slice(-6) : [`CLI exited with status ${exit_code}`],
          cmd: state.lastRunCmd,
          detail: state.lastLogTail.join("\n"),
        });
      }
    },
  };
}

export async function runQuantizeJob(payload, { checkedDst = null } = {}) {
  hooks.showQuantizeRightTab("output");
  resetQuantizeOutput("starting", "Launching CLI…");
  $("summary").classList.remove("show");
  setGlobalRunning(true, "quantize");
  const kpis = {};
  state.lastLogTail = [];
  state.lastRunCmd = "";
  const stopTimer = startElapsedTimer("qElapsed");

  updateProgressUI("q", { phase: "starting", i: 0, n: 0, pct: 0, label: "Launching CLI…" });
  appendLog("quantize", "── starting main.py quantize", "sys");

  try {
    await api.runQuantize(
      payload,
      makeQuantizeHandlers(kpis, {
        srcPath: (payload.src && payload.src[0]) || "",
        dstInfo: checkedDst,
        dstNorm: payload.dst || "",
        flags: payload.flags || {},
      })
    );
  } catch (err) {
    appendLog("quantize", `error: ${err.message}`, "err");
    showErrorModal({ title: "Quantization request failed", errors: [err.message], cmd: state.lastRunCmd });
  } finally {
    stopTimer();
    setGlobalRunning(false);
  }
}

export async function runCompareJob(payload) {
  hooks.showCompareRightTab("output");
  resetCompareOutput();
  setGlobalRunning(true, "compare");
  state.lastLogTail = [];
  state.lastRunCmd = "";
  state.cmpLastFinishedRun = null;

  const stopTimer = startElapsedTimer("cmpElapsed");

  updateProgressUI("cmp", { phase: "samples", i: 0, n: 0, pct: 0, label: "Loading ComfyUI & models…" });
  appendLog("compare", "── starting main.py compare", "sys");

  try {
    await api.runCompare(payload, makeCompareHandlers());
  } catch (err) {
    appendLog("compare", `error: ${err.message}`, "err");
    showErrorModal({ title: "Comparison request failed", errors: [err.message], cmd: state.lastRunCmd });
  } finally {
    stopTimer();
    setGlobalRunning(false);
  }
}

export function resetInspectorOutput(phaseText = "idle", label = "Waiting for weight analysis") {
  $("insPhasePill").textContent = phaseText;
  $("insPhasePill").className = "pill cyan";
  $("insProgLabel").textContent = label;
  $("insPct").textContent = "0%";
  $("insCount").textContent = "0/0";
  $("insElapsed").textContent = "0.0s";
  $("insEta").textContent = "–";
  $("insEta").title = "";
  $("insProgFill").style.width = "0%";
  $("insProgFill").className = "progfill";
  $("insSubWrap").classList.add("hidden");
  $("insConsole").innerHTML = "";
}

function makeWeightCompareHandlers() {
  return {
    onCmd: ({ argv }) => {
      state.lastRunCmd = (argv || []).join(" ");
      const el = $("insCmdPreview");
      if (el) el.textContent = state.lastRunCmd;
    },
    onMeta: (m) => {
      if (m && m.result_id) state.inspector.resultId = m.result_id;
    },
    onProgress: (p) => updateProgressUI("ins", p),
    onLog: (line, replace = false) => {
      appendLog("weight-compare", line, "", { replace });
      if (replace && state.lastLogTail.length) state.lastLogTail[state.lastLogTail.length - 1] = line;
      else {
        state.lastLogTail.push(line);
        if (state.lastLogTail.length > 40) state.lastLogTail.shift();
      }
    },
    onDone: async ({ exit_code }) => {
      const ok = exit_code === 0;
      const pill = $("insPhasePill");
      if (pill) {
        pill.textContent = ok ? "completed" : `failed (${exit_code})`;
        pill.className = "pill " + (ok ? "ok" : "err");
      }
      const fill = $("insProgFill");
      if (fill) {
        if (ok) fill.style.width = "100%";
        fill.className = "progfill " + (ok ? "ok" : "err");
      }
      appendLog("weight-compare", `── exited with code ${exit_code}`, ok ? "ok" : "err");
      if (ok) {
        await hooks.inspectorMetricsReady();
      } else {
        const errLines = state.lastLogTail.filter((l) => /^error:|Error:|Traceback/i.test(l));
        showErrorModal({
          title: "Weight analysis failed",
          code: exit_code,
          errors: errLines.length ? errLines.slice(-6) : [`CLI exited with status ${exit_code}`],
          cmd: state.lastRunCmd,
          detail: state.lastLogTail.join("\n"),
        });
      }
    },
  };
}

export async function runWeightCompareJob(payload) {
  hooks.showView("inspector");
  resetInspectorOutput("starting", "Launching compare-weights…");
  setGlobalRunning(true, "weight-compare");
  state.lastLogTail = [];
  state.lastRunCmd = "";
  state.inspector.resultId = null;
  const stopTimer = startElapsedTimer("insElapsed");
  updateProgressUI("ins", { phase: "compare_weights", i: 0, n: 0, pct: 0, label: "Scoring weights…" });
  appendLog("weight-compare", "── starting main.py compare-weights", "sys");
  try {
    const res = await api.runWeightCompare(payload);
    if (res && res.result_id) state.inspector.resultId = res.result_id;
    const jobId = res && res.job && res.job.id != null ? res.job.id : null;
    await api.streamJob(0, makeWeightCompareHandlers(), { jobId });
  } catch (err) {
    appendLog("weight-compare", `error: ${err.message}`, "err");
    showErrorModal({ title: "Weight analysis request failed", errors: [err.message], cmd: state.lastRunCmd });
  } finally {
    stopTimer();
    setGlobalRunning(false);
  }
}

export function resetPatchOutput(phaseText = "idle", label = "Waiting for patch") {
  $("patchDoneBanner")?.classList.add("hidden");
  $("patchPhasePill").textContent = phaseText;
  $("patchPhasePill").className = "pill accent";
  $("patchProgLabel").textContent = label;
  $("patchPct").textContent = "0%";
  $("patchCount").textContent = "0/0";
  $("patchElapsed").textContent = "0.0s";
  $("patchEta").textContent = "–";
  $("patchEta").title = "";
  $("patchProgFill").style.width = "0%";
  $("patchProgFill").className = "progfill";
  $("patchConsole").innerHTML = "";
}

function makePatchHandlers({ srcPath = "", dstInfo = null, dstNorm = "" } = {}) {
  return {
    onCmd: ({ argv }) => {
      state.lastRunCmd = (argv || []).join(" ");
      const el = $("patchCmdPreview");
      if (el) el.textContent = state.lastRunCmd;
    },
    onProgress: (p) => updateProgressUI("patch", p),
    onLog: (line, replace = false) => {
      appendLog("patch", line, "", { replace });
      if (replace && state.lastLogTail.length) state.lastLogTail[state.lastLogTail.length - 1] = line;
      else {
        state.lastLogTail.push(line);
        if (state.lastLogTail.length > 40) state.lastLogTail.shift();
      }
    },
    onDone: async ({ exit_code, dst, dst_path, src }) => {
      const ok = exit_code === 0;
      $("patchPhasePill").textContent = ok ? "completed" : `failed (${exit_code})`;
      $("patchPhasePill").className = "pill " + (ok ? "ok" : "err");
      if (ok) $("patchProgFill").style.width = "100%";
      $("patchProgFill").className = "progfill " + (ok ? "ok" : "err");
      $("patchEta").textContent = ok ? "0.0s" : "–";
      $("patchEta").title = "";
      appendLog("patch", `── exited with code ${exit_code}`, ok ? "ok" : "err");
      if (ok) {
        await hooks.loadModels({ refresh: true });
        const shownDst = (dstInfo && dstInfo.normalized) || dstNorm || dst || "";
        const resolvedPath =
          dst_path
          || (dstInfo && dstInfo.path)
          || (state.models.find((m) => m.name === shownDst)?.path)
          || "";
        state.patch.lastSaved = { src: srcPath || src || state.patch.src, dstPath: resolvedPath, dstNorm: shownDst };
        $("patchDoneText").textContent = `✓ Patched ${shownDst || resolvedPath}`;
        $("patchGoCompareBtn")?.classList.toggle("hidden", !(state.env && state.env.comfyui && resolvedPath));
        $("patchGoInspectBtn")?.classList.toggle("hidden", !resolvedPath);
        $("patchDoneBanner")?.classList.remove("hidden");
      } else {
        const errLines = state.lastLogTail.filter((l) => /^error:|Error:|Traceback/i.test(l));
        showErrorModal({
          title: "Checkpoint patch failed",
          code: exit_code,
          errors: errLines.length ? errLines.slice(-6) : [`CLI exited with status ${exit_code}`],
          cmd: state.lastRunCmd,
          detail: state.lastLogTail.join("\n"),
        });
      }
    },
  };
}

export async function runPatchJob(payload, { checkedDst = null } = {}) {
  resetPatchOutput("starting", "Streaming patched checkpoint…");
  setGlobalRunning(true, "patch");
  state.lastLogTail = [];
  state.lastRunCmd = "";
  const stopTimer = startElapsedTimer("patchElapsed");
  updateProgressUI("patch", { phase: "patch", i: 0, n: 0, pct: 0, label: "Starting patch…" });
  appendLog("patch", "── starting main.py patch", "sys");
  try {
    await api.runPatch(
      payload,
      makePatchHandlers({
        srcPath: payload.src || "",
        dstInfo: checkedDst,
        dstNorm: payload.dst || "",
      })
    );
  } catch (err) {
    appendLog("patch", `error: ${err.message}`, "err");
    showErrorModal({ title: "Patch request failed", errors: [err.message], cmd: state.lastRunCmd });
  } finally {
    stopTimer();
    setGlobalRunning(false);
  }
}

export function resetPlanOutput(phaseText = "starting", label = "Preparing Auto-Plan…") {
  if ($("planPhasePill")) {
    $("planPhasePill").textContent = phaseText;
    $("planPhasePill").className = "pill cyan";
  }
  if ($("planProgLabel")) $("planProgLabel").textContent = label;
  if ($("planPct")) $("planPct").textContent = "0%";
  if ($("planCount")) $("planCount").textContent = "0/7";
  if ($("planElapsed")) $("planElapsed").textContent = "0.0s";
  if ($("planEta")) { $("planEta").textContent = "–"; $("planEta").title = ""; }
  if ($("planProgFill")) { $("planProgFill").style.width = "0%"; $("planProgFill").className = "progfill"; }
  if ($("planConsole")) $("planConsole").innerHTML = "";
}

function makePlanHandlers({ modelPath = "" } = {}) {
  let resultId = null;
  let metaModel = modelPath;
  return {
    onCmd: ({ argv }) => {
      state.lastRunCmd = (argv || []).join(" ");
      appendLog("plan", "$ " + state.lastRunCmd, "sys");
    },
    onMeta: (m) => {
      if (m && m.result_id) resultId = m.result_id;
      if (m && m.model) metaModel = m.model;
    },
    onProgress: (p) => updateProgressUI("plan", p),
    onLog: (line, replace = false) => {
      if (replace && state.lastLogTail.length) state.lastLogTail[state.lastLogTail.length - 1] = line;
      else {
        state.lastLogTail.push(line);
        if (state.lastLogTail.length > 40) state.lastLogTail.shift();
      }
      appendLog("plan", line, "", { replace });
    },
    onDone: async ({ exit_code, status, result_id, model }) => {
      const rid = result_id || resultId;
      const mPath = model || metaModel;
      const cancelled = status === "cancelled";
      appendLog(
        "plan",
        cancelled ? "── cancelled" : `── finished (exit ${exit_code})`,
        cancelled ? "warn" : exit_code === 0 ? "ok" : "err"
      );
      if (cancelled) {
        if ($("planPhasePill")) { $("planPhasePill").textContent = "cancelled"; $("planPhasePill").className = "pill warn"; }
        if ($("planProgLabel")) $("planProgLabel").textContent = "Cancelled by user";
        await hooks.onPlanJobDone({ ok: false, cancelled: true });
      } else if (exit_code === 0 && rid) {
        if ($("planPhasePill")) { $("planPhasePill").textContent = "done"; $("planPhasePill").className = "pill ok"; }
        if ($("planProgLabel")) $("planProgLabel").textContent = "Auto-Plan complete";
        if ($("planPct")) $("planPct").textContent = "100%";
        if ($("planProgFill")) $("planProgFill").style.width = "100%";
        await Promise.all([
          hooks.refreshModelAssets(),
          hooks.onPlanJobDone({ ok: true, resultId: rid, modelPath: mPath }),
        ]);
      } else {
        if ($("planPhasePill")) { $("planPhasePill").textContent = "error"; $("planPhasePill").className = "pill err"; }
        if ($("planProgLabel")) $("planProgLabel").textContent = `Exited with status ${exit_code}`;
        const errLines = state.lastLogTail.filter((l) => /^error:|Error:|Traceback/i.test(l));
        await hooks.onPlanJobDone({ ok: false, exitCode: exit_code });
        showErrorModal({
          title: "Auto-Plan failed",
          code: exit_code,
          errors: errLines.length ? errLines.slice(-6) : [`CLI exited with status ${exit_code}`],
          cmd: state.lastRunCmd,
          detail: state.lastLogTail.join("\n"),
        });
      }
    },
  };
}

export async function runPlanJob(payload) {
  resetPlanOutput("starting", "Starting Auto-Plan…");
  setGlobalRunning(true, "plan");
  state.lastLogTail = [];
  state.lastRunCmd = "";
  const stopTimer = startElapsedTimer("planElapsed");
  updateProgressUI("plan", { phase: "plan", i: 0, n: 7, pct: 0, label: "Starting Auto-Plan…" });
  appendLog("plan", "── starting main.py plan", "sys");
  try {
    await api.runPlan(payload, makePlanHandlers({ modelPath: payload.model || "" }));
  } catch (err) {
    appendLog("plan", `error: ${err.message}`, "err");
    await hooks.onPlanJobDone({ ok: false, error: err.message });
    showErrorModal({ title: "Auto-Plan request failed", errors: [err.message], cmd: state.lastRunCmd });
  } finally {
    stopTimer();
    setGlobalRunning(false);
  }
}

/**
 * Re-attach to an in-flight server job if the browser tab was refreshed or reopened mid-run.
 */
export async function reconnectActiveJob() {
  let st;
  try {
    st = await api.getJobStatus();
  } catch (_) {
    return;
  }
  if (!st || !st.active || !st.kind) return;

  const kind =
    st.kind === "compare"
      ? "compare"
      : st.kind === "weight-compare"
        ? "weight-compare"
        : st.kind === "patch"
          ? "patch"
          : st.kind === "plan"
            ? "plan"
            : "quantize";
  const prefix =
    kind === "compare"
      ? "cmp"
      : kind === "weight-compare"
        ? "ins"
        : kind === "patch"
          ? "patch"
          : kind === "plan"
            ? "plan"
            : "q";
  hooks.showView(kind === "weight-compare" ? "inspector" : kind === "plan" ? "quantize" : kind);
  if (kind === "compare") {
    hooks.showCompareRightTab("output");
    resetCompareOutput();
  } else if (kind === "weight-compare") {
    resetInspectorOutput("running", "Reconnected to running job…");
    hooks.restoreInspectorSelection(st.meta || {});
  } else if (kind === "patch") {
    resetPatchOutput("running", "Reconnected to running patch job…");
  } else if (kind === "plan") {
    resetPlanOutput("running", "Reconnected to running Auto-Plan…");
    hooks.openAutoPlanModal({ reopenRunning: true });
  } else {
    hooks.showQuantizeRightTab("output");
    resetQuantizeOutput("running", "Reconnected to running job…");
    $("summary").classList.remove("show");
  }
  setGlobalRunning(true, kind);
  state.lastLogTail = [];
  state.lastRunCmd = Array.isArray(st.argv) ? st.argv.join(" ") : "";
  appendLog(kind, `── reconnected to active ${kind} job #${st.id}`, "sys");
  if (st.progress) updateProgressUI(prefix, st.progress);

  const initElapsed = st.elapsed_s != null && Number.isFinite(Number(st.elapsed_s))
    ? Math.max(0, Number(st.elapsed_s))
    : Math.max(0, (Date.now() - (st.started_at ? st.started_at * 1000 : Date.now())) / 1000);
  const elapId =
    kind === "compare"
      ? "cmpElapsed"
      : kind === "weight-compare"
        ? "insElapsed"
        : kind === "patch"
          ? "patchElapsed"
          : kind === "plan"
            ? "planElapsed"
            : "qElapsed";
  const stopTimer = startElapsedTimer(elapId, initElapsed);

  const kpis = {};
  const handlers =
    kind === "compare"
      ? makeCompareHandlers()
      : kind === "weight-compare"
        ? makeWeightCompareHandlers()
        : kind === "patch"
          ? makePatchHandlers({ dstNorm: (st.meta && st.meta.dst) || "", srcPath: (st.meta && st.meta.src) || "" })
          : kind === "plan"
            ? makePlanHandlers({ modelPath: (st.meta && st.meta.model) || "" })
            : makeQuantizeHandlers(kpis, { dstNorm: (st.meta && st.meta.dst) || "" });

  try {
    await api.streamJob(0, handlers, { jobId: st.id != null ? st.id : null });
  } catch (err) {
    appendLog(kind, `reconnect stream error: ${err.message}`, "warn");
  } finally {
    stopTimer();
    setGlobalRunning(false);
  }
}

export async function handleCancel() {
  try {
    await api.cancelRun();
    appendLog(state.runningKind || "quantize", "── cancel requested", "warn");
  } catch (err) {
    showErrorModal({ title: "Cancel failed", errors: [err.message] });
  }
}
