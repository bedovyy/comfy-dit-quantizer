/**
 * comfy-dit-quantizer WebUI controller.
 *
 * Pure UI layer: communicates exclusively through `window.DQApi` (`api.js`),
 * reads CLI vocabulary & defaults from `/api/env` (`/api/schema`), never
 * duplicates quantization math or CLI flag serialization.
 */
(function () {
  "use strict";

  const api = window.DQApi;
  const $ = (id) => document.getElementById(id);

  // ---------------------------------------------------------------------------
  // State
  // ---------------------------------------------------------------------------
  const state = {
    env: null,
    schema: null,
    view: "quantize",
    running: false,
    runningKind: null, // "quantize" | "compare"
    models: [],
    clips: [],
    cfgInfo: null,
    cfgDirty: false,
    runs: [],
    selectedRun: null,
    selectedResult: null,
    lastRunCmd: "",
    lastLogTail: [],
    t2LastFinishedRun: null,
    ab: {
      mode: "split", // "split" | "side" | "diff"
      zoom: "fit",   // "fit" | "100" | "200"
      splitPct: 50,
      sample: "",
      modelA: "",
      modelB: "",
      step: null,
      dragging: false,
    },
  };

  // ---------------------------------------------------------------------------
  // Utilities
  // ---------------------------------------------------------------------------
  const esc = (s) =>
    String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const isNil = (v) => v === null || v === undefined || !Number.isFinite(Number(v));
  const fix = (v, d = 2) => (isNil(v) ? "–" : Number(v).toFixed(d));
  const sci = (v) => (isNil(v) ? "–" : Number(v).toExponential(2).replace(/e([+-])(\d)$/, "e$10$2"));

  function fmtDur(sec) {
    if (isNil(sec) || sec < 0) return "–";
    const s = Math.round(Number(sec));
    if (s < 60) return `${Number(sec).toFixed(1)}s`;
    const m = Math.floor(s / 60);
    const r = s % 60;
    if (m < 60) return `${m}m ${String(r).padStart(2, "0")}s`;
    const h = Math.floor(m / 60);
    return `${h}h ${m % 60}m`;
  }

  function stepOf(filename) {
    const m = /s(\d+)\.png$/i.exec(String(filename || ""));
    return m ? Number(m[1]) : -1;
  }

  // ---------------------------------------------------------------------------
  // Theme (Dark / Light)
  // ---------------------------------------------------------------------------
  function applyTheme(theme) {
    const t = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", t);
    $("themeToggle").textContent = t === "dark" ? "☀ Light" : "☾ Dark";
    try { localStorage.setItem("dq_theme", t); } catch (_) {}
  }

  function initTheme() {
    let saved = null;
    try { saved = localStorage.getItem("dq_theme"); } catch (_) {}
    if (!saved && window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches) {
      saved = "light";
    }
    applyTheme(saved || "dark");
    $("themeToggle").addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme");
      applyTheme(cur === "dark" ? "light" : "dark");
    });
  }

  // ---------------------------------------------------------------------------
  // Error Modal (Backend / CLI errors)
  // ---------------------------------------------------------------------------
  function showErrorModal({ title = "Error", code = null, errors = [], cmd = "", detail = "" }) {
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

  function closeErrorModal() {
    $("errorModal").classList.remove("open");
  }

  function initModal() {
    $("modalCloseX").addEventListener("click", closeErrorModal);
    $("modalOk").addEventListener("click", closeErrorModal);
    $("errorModal").addEventListener("click", (e) => {
      if (e.target === $("errorModal")) closeErrorModal();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeErrorModal();
    });
    $("modalCopy").addEventListener("click", () => {
      const text = [
        $("modalTitle").textContent,
        $("modalErrors").innerText,
        $("modalCmdWrap").classList.contains("hidden") ? "" : "CMD: " + $("modalCmd").textContent,
        $("modalDetailWrap").classList.contains("hidden") ? "" : "\n" + $("modalDetail").textContent,
      ].filter(Boolean).join("\n");
      navigator.clipboard?.writeText(text).catch(() => {});
    });
  }

  // ---------------------------------------------------------------------------
  // Sidebar Navigation
  // ---------------------------------------------------------------------------
  function showView(name) {
    state.view = name;
    for (const v of ["quantize", "compare", "results"]) {
      const id = "view" + v[0].toUpperCase() + v.slice(1);
      const navId = "nav" + v[0].toUpperCase() + v.slice(1);
      $(id).classList.toggle("active", v === name);
      $(navId).classList.toggle("active", v === name);
    }
    if (name === "results") {
      if (!state.runs.length) loadT2Runs().then(() => {
        if (!state.selectedRun && state.runs.length) selectT2Run(state.runs[0].name);
      });
      else if (!state.selectedRun) selectT2Run(state.runs[0].name);
    }
  }

  function initNav() {
    document.querySelectorAll(".nav-item[data-view]").forEach((btn) => {
      btn.addEventListener("click", () => showView(btn.dataset.view));
    });
  }

  // ---------------------------------------------------------------------------
  // Console Logging
  // ---------------------------------------------------------------------------
  const stickMap = { quantize: true, compare: true };

  function bindConsoleScroll(el, key) {
    el.addEventListener("scroll", () => {
      stickMap[key] = el.scrollHeight - el.scrollTop - el.clientHeight < 40;
    });
  }

  function appendLog(kind, text, cls = "") {
    const box = kind === "compare" ? $("t2console") : $("console");
    const div = document.createElement("div");
    let lineCls = cls;
    if (!lineCls) {
      if (/^(error:|traceback|.*Error:)/i.test(text)) lineCls = "err";
      else if (/^(warning:|note:)/i.test(text)) lineCls = "warn";
    }
    div.className = "ln " + lineCls;
    div.textContent = text;
    box.appendChild(div);
    if (box.childElementCount > 3000) box.removeChild(box.firstChild);
    if (stickMap[kind]) box.scrollTop = box.scrollHeight;
  }

  // ---------------------------------------------------------------------------
  // Environment & Schema Boot
  // ---------------------------------------------------------------------------
  function fillSelectOptions(sel, items, { keepFirst = false, preserveValue = true } = {}) {
    const prev = preserveValue ? sel.value : "";
    const prevMulti = preserveValue && sel.multiple
      ? new Set([...sel.selectedOptions].map((o) => o.value))
      : null;
    const first = keepFirst ? sel.querySelector("option:first-child") : null;
    sel.innerHTML = "";
    if (first) sel.appendChild(first);
    for (const it of items || []) {
      const o = document.createElement("option");
      if (it && typeof it === "object") {
        o.value = it.path ?? it.value ?? "";
        o.textContent = it.name ?? it.label ?? o.value;
        if (it.path) o.title = it.path;
      } else {
        o.value = o.textContent = String(it);
      }
      if (prevMulti && prevMulti.has(o.value)) o.selected = true;
      sel.appendChild(o);
    }
    if (!sel.multiple && preserveValue && prev && [...sel.options].some((o) => o.value === prev)) {
      sel.value = prev;
    }
  }

  function populateFromSchema(schema) {
    if (!schema) return;
    const cat = schema.catalog || {};
    fillSelectOptions($("algorithm"), cat.algorithms || [], { keepFirst: true });
    fillSelectOptions($("scale"), cat.scales || [], { keepFirst: true });
    fillSelectOptions($("downcast"), cat.dtypes || [], { keepFirst: true });
    fillSelectOptions($("calibMode"), schema.calibration_modes || ["global", "sequential"]);
    fillSelectOptions($("computeDtype"), schema.compute_dtypes || ["auto", "fp32", "bf16"]);
    fillSelectOptions($("hessianDtype"), schema.hessian_dtypes || ["fp16", "fp32"]);
    if (schema.t2) {
      fillSelectOptions($("t2Pixels"), schema.t2.pixels_choices || ["final", "none", "all"]);
      fillSelectOptions($("t2ImagesSteps"), schema.t2.images_steps_choices || ["auto", "final", "all"]);
    }
  }

  function renderEnvStrip(env) {
    const pills = [];
    if (env.gpu) pills.push(`<span class="env-pill gpu" title="${esc(env.gpu)}">GPU · ${esc(env.gpu)}</span>`);
    else pills.push(`<span class="env-pill warn">No GPU detected</span>`);
    if (env.comfyui) pills.push(`<span class="env-pill" title="${esc(env.comfyui)}">ComfyUI · ok</span>`);
    else pills.push(`<span class="env-pill warn" title="Start server with --comfyui for calibration & T2">ComfyUI · unset</span>`);
    pills.push(`<span class="env-pill" title="${esc(env.models_dir)}">models: ${esc(env.models_dir)}</span>`);
    pills.push(`<span class="env-pill">${(env.configs || []).length} configs</span>`);
    $("envStrip").innerHTML = pills.join("");
  }

  async function loadEnv() {
    try {
      const env = await api.getEnv();
      state.env = env;
      state.schema = env.schema;
      renderEnvStrip(env);
      populateFromSchema(env.schema);
      fillSelectOptions($("config"), env.configs || [], { preserveValue: true });
      fillSelectOptions($("t2Samples"), env.samples || [], { preserveValue: true });
      await Promise.all([
        loadConfig($("config").value),
        loadSampleSpec($("t2Samples").value),
        loadModels(),
      ]);
      updateQuantizeUI();
      updateT2UI();
    } catch (err) {
      $("envStrip").innerHTML = `<span class="env-pill warn">env error: ${esc(err.message)}</span>`;
      showErrorModal({ title: "Failed to load environment", errors: [err.message] });
    }
  }

  async function loadModels() {
    const cfg = $("config").value;
    try {
      const [models, clips] = await Promise.all([
        api.listFiles("models", cfg),
        api.listFiles("clip", cfg),
      ]);
      state.models = models || [];
      state.clips = clips || [];
      renderModelSelects();
    } catch (err) {
      appendLog("quantize", `Failed to list models: ${err.message}`, "err");
    }
  }

  function renderModelSelects() {
    const qFilter = ($("modelFilter").value || "").trim().toLowerCase();
    const t2Filter = ($("t2ModelFilter").value || "").trim().toLowerCase();
    const filterItems = (q) =>
      q ? state.models.filter((m) => m.name.toLowerCase().includes(q)) : state.models;

    fillSelectOptions($("models"), filterItems(qFilter), { preserveValue: true });
    fillSelectOptions($("t2Ref"), state.models, { preserveValue: true });
    fillSelectOptions($("t2Cands"), filterItems(t2Filter), { preserveValue: true });
    updateQuantizeUI();
    updateT2UI();
  }

  // ---------------------------------------------------------------------------
  // Config Loading, Inspection, and Contextual Calibration UI
  // ---------------------------------------------------------------------------
  async function loadConfig(name) {
    if (!name) return;
    try {
      const text = await api.getConfig(name);
      $("configText").value = text;
      state.cfgDirty = false;
      $("cfgDirtyHint").textContent = "";
      await inspectConfigText(name, text);
    } catch (err) {
      $("configText").value = "";
      state.cfgInfo = { ok: false, parse_error: err.message };
      renderConfigBadges();
    }
  }

  let inspectTimer = null;
  function scheduleInspect() {
    clearTimeout(inspectTimer);
    inspectTimer = setTimeout(() => inspectConfigText($("config").value, $("configText").value), 180);
  }

  async function inspectConfigText(name, text) {
    try {
      state.cfgInfo = await api.inspectConfig({ name, text });
    } catch (err) {
      state.cfgInfo = { ok: false, parse_error: err.message };
    }
    renderConfigBadges();
    updateQuantizeUI();
  }

  function renderConfigBadges() {
    const box = $("cfgBadges");
    const info = state.cfgInfo;
    if (!info) { box.innerHTML = ""; return; }
    if (!info.ok) {
      box.innerHTML = `<span class="pill err">parse error: ${esc(info.parse_error)}</span>`;
      return;
    }
    const pills = [];
    for (const p of info.policies || []) pills.push(`<span class="pill accent">${esc(p)}</span>`);
    pills.push(`<span class="pill violet">algo: ${esc(info.algorithm)}</span>`);
    pills.push(`<span class="pill">scale: ${esc(info.scale)}</span>`);
    if (info.needs_hessian) {
      const mode = info.calibration_effective?.mode || "global";
      pills.push(`<span class="pill cyan">mode: ${esc(mode)}</span>`);
    }
    if (info.uses_awq) pills.push(`<span class="pill ok">AWQ-Lite</span>`);
    if (info.uses_input_scale) pills.push(`<span class="pill ok">input_scale</span>`);
    if (info.has_clip) pills.push(`<span class="pill">clip: ${esc(info.clip.path)}</span>`);
    else if (info.needs_comfyui) pills.push(`<span class="pill warn">no calibration.clip</span>`);
    box.innerHTML = pills.join("");
  }

  function effectiveQuantizeState() {
    const info = state.cfgInfo && state.cfgInfo.ok ? state.cfgInfo : null;
    const defaults = (state.schema && state.schema.calibration_defaults) || {};
    const effCal = (info && info.calibration_effective) || defaults;

    const algoOverride = $("algorithm").value;
    const cfgAlgo = info ? info.algorithm : "rtn";
    const effAlgo = algoOverride || cfgAlgo;

    const scaleOverride = $("scale").value;
    const cfgScale = info ? info.scale : "amax";
    const effScale = scaleOverride || cfgScale;

    const isAutoCal = $("calibAuto").checked;
    const isGptaq = effAlgo === "gptaq";
    const ruleNeedsCal = info ? (info.rule_only_needs_hessian || info.uses_awq || info.uses_input_scale) : false;
    const needsCal = effAlgo !== "rtn" || ruleNeedsCal;

    // Effective mode: in Auto, show config's mode (or sequential if gptaq); in manual, user's select
    let effMode = isAutoCal ? (effCal.mode || "global") : ($("calibMode").value || effCal.mode || "global");
    if (isAutoCal && isGptaq && effMode !== "sequential") effMode = "sequential";

    return { info, effCal, effAlgo, cfgAlgo, effScale, cfgScale, isAutoCal, isGptaq, needsCal, effMode };
  }

  function updateQuantizeUI() {
    const s = effectiveQuantizeState();
    const isDryRun = $("test").checked;
    const isCalOnly = $("calibrateOnly").checked;

    $("cfgAlgoHint").textContent = `cfg: ${s.cfgAlgo}`;
    $("cfgScaleHint").textContent = `cfg: ${s.cfgScale}`;
    $("effectiveAlgoPill").textContent = s.effAlgo + (s.needsCal ? ` · ${s.effMode}` : "");

    // Destination path & source count
    $("dstWrap").classList.toggle("hidden", isDryRun || isCalOnly);
    $("srcReqStar").classList.toggle("hidden", isDryRun);
    const selectedSrcs = [...$("models").selectedOptions].map((o) => o.value);
    $("srcCountHint").textContent = `${selectedSrcs.length} selected`;

    // Contextual Calibration visibility
    const calSec = $("calibSection");
    calSec.classList.toggle("hidden", !s.needsCal);
    if (s.needsCal) {
      const auto = s.isAutoCal;
      $("calibAutoBadge").textContent = auto ? "read-only defaults" : "manual CLI overrides";
      $("calibAutoBadge").className = "pill " + (auto ? "cyan" : "warn");

      const calInputs = [
        "calibMode", "computeDtype", "hessianDir", "hessianDtype",
        "calibGroups", "perBlock", "actorder", "calibSteps", "calibRes", "calibPrompts",
      ];
      for (const id of calInputs) $(id).disabled = auto;

      // When Auto is enabled, mirror exact effective defaults into disabled fields
      if (auto) {
        $("calibMode").value = s.effMode;
        $("computeDtype").value = s.effCal.compute_dtype || "auto";
        $("hessianDir").value = s.effCal.hessian_dir || "";
        $("hessianDtype").value = s.effCal.hessian_dtype || "fp16";
        $("calibGroups").value = s.effCal.groups ?? "";
        $("perBlock").value = s.effCal.per_block ?? "";
        $("actorder").value = "";
        $("actorder").options[0].textContent = `(default: ${String(Boolean(s.effCal.actorder))})`;
        $("calibSteps").value = s.effCal.steps ?? "";
        $("calibRes").value = s.effCal.resolution ?? "";
        $("calibPrompts").value = s.effCal.prompts || "";
      } else {
        $("actorder").options[0].textContent = `(config: ${String(Boolean(s.effCal.actorder))})`;
      }

      // Mode-scoped visibility: hide sequential knobs in global mode and vice versa
      const showGlobal = s.effMode === "global";
      $("globalModeFields").classList.toggle("hidden", !showGlobal);
      $("seqModeFields").classList.toggle("hidden", showGlobal);

      // Algorithm-scoped visibility: PTQ knobs only for gptq/ldlq/gptaq; GPTAQ info only for gptaq
      const isPtq = s.effAlgo !== "rtn";
      $("ptqAlgoFields").classList.toggle("hidden", !isPtq);
      $("gptaqDefaultsBox").classList.toggle("hidden", !s.isGptaq);
      if (s.isGptaq) {
        $("gptaqInfo").value = `alpha=${s.effCal.alpha ?? 1.0}, trust=${Boolean(s.effCal.trust ?? true)}`;
      }

      // Context pills showing remaining read-only config defaults at a glance
      const cp = [];
      cp.push(`<span class="pill">cfg=${esc(s.effCal.cfg)}</span>`);
      cp.push(`<span class="pill">sampler=${esc(s.effCal.sampler)}/${esc(s.effCal.scheduler)}</span>`);
      if (isPtq) {
        cp.push(`<span class="pill">damp=${esc(s.effCal.damp)}</span>`);
        if (s.effAlgo !== "ldlq") {
          cp.push(`<span class="pill">block=${esc(s.effCal.block)} carry=${esc(s.effCal.carry)}</span>`);
        }
        if (s.effCal.refit_channel) cp.push(`<span class="pill ok">refit=${esc(s.effCal.refit_channel)}</span>`);
      }
      if (s.info?.uses_awq && s.effCal.awq) {
        cp.push(`<span class="pill ok">awq: step=${esc(s.effCal.awq.alpha_step)} tok=${esc(s.effCal.awq.tokens_per_step)}</span>`);
      }
      $("calibContextPills").innerHTML = cp.join("");
    }

    runQuantizePreflight(s, selectedSrcs);
    scheduleQuantizePreview();
  }

  function buildQuantizeFlags() {
    const s = effectiveQuantizeState();
    const f = {
      scale: $("scale").value,
      algorithm: $("algorithm").value,
      metrics: $("metrics").value,
      downcast: $("downcast").value,
      fail_under: $("failUnder").value.trim(),
      calibrate_only: $("calibrateOnly").checked,
      requantize: $("requantize").checked,
      verify: $("verify").checked,
      test: $("test").checked,
      quiet: $("quiet").checked,
      verbose: $("verbose").checked,
    };
    // Only send calibration CLI overrides when Calibration Auto is OFF!
    if (s.needsCal && !s.isAutoCal) {
      f.mode = $("calibMode").value;
      f.compute_dtype = $("computeDtype").value;
      if (f.mode === "global") {
        f.hessian_dir = $("hessianDir").value.trim();
        f.hessian_dtype = $("hessianDtype").value;
        f.calibration_groups = $("calibGroups").value.trim();
      } else {
        f.per_block = $("perBlock").value.trim();
      }
      if (s.effAlgo !== "rtn") {
        const ao = $("actorder").value;
        if (ao === "true" || ao === "false") f.actorder = ao;
      }
      f.calib_steps = $("calibSteps").value.trim();
      f.calib_resolution = $("calibRes").value.trim();
      f.prompts = $("calibPrompts").value.trim();
    }
    return f;
  }

  function quantizePayload() {
    const srcs = [...$("models").selectedOptions].map((o) => o.value);
    return {
      config: $("config").value,
      src: srcs,
      dst: $("dst").value.trim(),
      flags: buildQuantizeFlags(),
    };
  }

  // Stage 1: Instant frontend pre-flight checks BEFORE running
  function runQuantizePreflight(s, selectedSrcs) {
    const errs = [];
    const warns = [];
    const isDryRun = $("test").checked;
    const isCalOnly = $("calibrateOnly").checked;
    const dstVal = $("dst").value.trim();

    $("models").classList.remove("invalid");
    $("dst").classList.remove("invalid");
    $("calibMode").classList.remove("invalid");
    $("failUnder").classList.remove("invalid");

    if (!$("config").value) errs.push("Select a config file.");
    if (state.cfgInfo && !state.cfgInfo.ok) errs.push(`Config syntax error: ${state.cfgInfo.parse_error}`);
    if (state.cfgDirty) warns.push("Config editor has unsaved changes (click Save before running).");

    if (!isDryRun) {
      if (!selectedSrcs.length) {
        errs.push("Select at least one source model.");
        $("models").classList.add("invalid");
      }
      if (isCalOnly && selectedSrcs.length > 1) {
        errs.push("--calibrate-only accepts exactly one source model.");
        $("models").classList.add("invalid");
      }
      if (!isCalOnly) {
        if (!dstVal) {
          errs.push("Output path is required (e.g. quantized/model.safetensors).");
          $("dst").classList.add("invalid");
        } else if (!dstVal.endsWith(".safetensors")) {
          warns.push("Output path does not end with .safetensors.");
        }
      }
    }

    if (s.needsCal && !isDryRun) {
      if (state.env && !state.env.comfyui) {
        errs.push("Calibration requires ComfyUI — start webui/server.py with --comfyui.");
      }
      if (s.isGptaq && s.effMode !== "sequential") {
        errs.push("gptaq runs only in sequential mode (switch Calibration mode to sequential).");
        $("calibMode").classList.add("invalid");
      }
      if (s.info && !s.info.has_clip) {
        warns.push("Config has no calibration.clip — conditioning will be empty unless the model needs no CLIP.");
      }
    }

    const fu = $("failUnder").value.trim();
    if (fu) {
      const m = /^(?:(sqnr|cos|rel_fro|rel_max)=)?(-?\d+(?:\.\d+)?)$/.exec(fu);
      if (!m) {
        errs.push("Fail-under must be a number or KEY=NUMBER (sqnr|cos|rel_fro|rel_max).");
        $("failUnder").classList.add("invalid");
      }
    }

    renderPreflight($("qPreflight"), errs, warns, "Ready — all required fields satisfied");
    $("run").disabled = state.running || errs.length > 0;
    return errs;
  }

  function renderPreflight(box, errs, warns, okText) {
    if (errs.length) {
      box.className = "preflight err";
      box.innerHTML = `<strong>Pre-flight check (${errs.length} issue${errs.length > 1 ? "s" : ""})</strong><ul>` +
        errs.map((e) => `<li>${esc(e)}</li>`).join("") + "</ul>";
    } else if (warns.length) {
      box.className = "preflight warn";
      box.innerHTML = `<strong>Ready with note${warns.length > 1 ? "s" : ""}</strong><ul>` +
        warns.map((w) => `<li>${esc(w)}</li>`).join("") + "</ul>";
    } else {
      box.className = "preflight ok";
      box.innerHTML = `<strong>✓ ${esc(okText)}</strong>`;
    }
  }

  let qPreviewSeq = 0;
  let qPreviewTimer = null;
  function scheduleQuantizePreview() {
    clearTimeout(qPreviewTimer);
    qPreviewTimer = setTimeout(async () => {
      const seq = ++qPreviewSeq;
      try {
        const res = await api.previewQuantize(quantizePayload());
        if (seq === qPreviewSeq) $("cmdpreview").textContent = (res.argv || []).join(" ");
      } catch (err) {
        if (seq === qPreviewSeq) $("cmdpreview").textContent = "(preview unavailable: " + err.message + ")";
      }
    }, 100);
  }

  function suggestOutputPath() {
    const sel = $("models").selectedOptions[0];
    const cfg = ($("config").value || "").replace(/\.(yaml|yml|json)$/i, "").split("/").pop();
    const base = sel ? sel.textContent.replace(/\.safetensors$/i, "").split("/").pop() : "model";
    const s = effectiveQuantizeState();
    const suffix = [cfg || s.effAlgo, $("algorithm").value].filter(Boolean).join("-");
    $("dst").value = `quantized/${base}-${suffix}.safetensors`;
    updateQuantizeUI();
  }

  // ---------------------------------------------------------------------------
  // Quantize Validate & Run (SSE + Telemetry + KPI extraction)
  // ---------------------------------------------------------------------------
  async function handleValidate() {
    $("validate").disabled = true;
    const box = $("summary");
    box.className = "card summary-box show";
    box.innerHTML = `<span class="muted">Running CLI --validate-only…</span>`;
    try {
      const payload = quantizePayload();
      const res = await api.validateQuantize({
        config: payload.config,
        src: payload.src,
        overrides: payload.flags,
      });
      box.className = `card summary-box show ${res.ok ? "ok" : "err"}`;
      let html = `<div class="flex-row" style="justify-content:space-between">
        <strong style="color:var(--${res.ok ? "ok" : "err"})">${res.ok ? "✓ VALID" : "✕ INVALID"} (exit ${esc(res.exit_code)})</strong>
        <button class="xs" id="closeSummaryBtn">Hide</button>
      </div>`;
      if (res.memory) {
        const est = res.memory.estimate || {};
        const hw = res.memory.hardware || {};
        html += `<div class="kpi-strip" style="margin-top:6px">`;
        if (!isNil(est.vram_est_gib)) {
          const hwV = !isNil(hw.vram_total_gib) ? ` / ${fix(hw.vram_total_gib, 1)}` : "";
          html += `<div class="kpi"><span class="k">Est VRAM</span><span class="v">${fix(est.vram_est_gib, 1)}${hwV} GiB</span></div>`;
        }
        if (!isNil(est.ram_est_gib)) {
          const hwR = !isNil(hw.ram_total_gib) ? ` / ${fix(hw.ram_total_gib, 1)}` : "";
          html += `<div class="kpi"><span class="k">Est RAM</span><span class="v">${fix(est.ram_est_gib, 1)}${hwR} GiB</span></div>`;
        }
        if (!isNil(est.model_gib)) html += `<div class="kpi"><span class="k">Model</span><span class="v">${fix(est.model_gib, 2)} GiB</span></div>`;
        if (!isNil(est.n_passes)) html += `<div class="kpi"><span class="k">Calib Passes</span><span class="v">${esc(est.n_passes)}</span></div>`;
        html += `</div>`;
        for (const w of res.memory.warnings || []) {
          html += `<div class="pill warn" style="margin-top:5px">⚠ ${esc(w)}</div>`;
        }
        if (Array.isArray(est.notes) && est.notes.length) {
          html += `<div class="muted" style="margin-top:5px;font-size:10.5px">${est.notes.map((n) => "• " + esc(n)).join("<br>")}</div>`;
        }
      }
      if (res.errors && res.errors.length) {
        html += `<ul class="modal-err-list" style="margin-top:6px">${res.errors.map((e) => `<li>${esc(e)}</li>`).join("")}</ul>`;
        showErrorModal({ title: "CLI Validation Failed", code: res.exit_code, errors: res.errors });
      }
      if (res.ok && res.config) {
        html += `<details class="drawer" style="margin-top:6px"><summary>Resolved config JSON</summary><div class="drawer-body"><pre>${esc(JSON.stringify(res.config, null, 2).slice(0, 5000))}</pre></div></details>`;
      }
      box.innerHTML = html;
      $("closeSummaryBtn")?.addEventListener("click", () => box.classList.remove("show"));
    } catch (err) {
      box.className = "card summary-box show err";
      box.innerHTML = `<span style="color:var(--err)">${esc(err.message)}</span>`;
      showErrorModal({ title: "Validate request failed", errors: [err.message] });
    }
    $("validate").disabled = false;
  }

  function setGlobalRunning(on, kind = null) {
    state.running = on;
    state.runningKind = on ? kind : null;
    $("globalDot").classList.toggle("busy", on);
    $("globalStatus").textContent = on ? `${kind} running…` : "idle";
    $("badgeQuantize").classList.toggle("hidden", !(on && kind === "quantize"));
    $("badgeQuantize").classList.toggle("live", on && kind === "quantize");
    $("badgeCompare").classList.toggle("hidden", !(on && kind === "compare"));
    $("badgeCompare").classList.toggle("live", on && kind === "compare");
    $("cancel").disabled = !on;
    $("t2Cancel").disabled = !on;
    $("config").disabled = on;
    updateQuantizeUI();
    updateT2UI();
  }

  const PHASE_LABELS = {
    prompts: ["calibrating prompts", "violet"],
    input_scale: ["calibrating input_scale", "violet"],
    awq: ["calibrating AWQ", "violet"],
    blocks: ["sequential PTQ", "violet"],
    quantize: ["quantizing weights", "accent"],
    samples: ["sampling latents", "cyan"],
    pixels: ["scoring pixels (GPU)", "violet"],
    images: ["saving PNGs", "accent"],
  };

  function updateProgressUI(prefix, p) {
    const pillEl = $(prefix + "PhasePill");
    const lblEl = $(prefix + "ProgLabel");
    const pctEl = $(prefix + "Pct");
    const cntEl = $(prefix + "Count");
    const elapEl = $(prefix + "Elapsed");
    const etaEl = $(prefix + "Eta");
    const fillEl = prefix === "q" ? $("progfill") : $("t2progfill");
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

    if (p.elapsed_s !== null && p.elapsed_s !== undefined) elapEl.textContent = fmtDur(p.elapsed_s);
    etaEl.textContent = p.eta_s !== null && p.eta_s !== undefined ? fmtDur(p.eta_s) : "–";

    if (p.steps && p.steps > 1 && p.step !== null && p.step !== undefined) {
      subWrap.classList.remove("hidden");
      subFill.style.width = `${Math.min(100, Math.round((100 * p.step) / p.steps))}%`;
    } else {
      subWrap.classList.add("hidden");
    }
  }

  function extractBuildKpis(line, kpis) {
    // Parse CLI summary output cleanly for live KPI chips without coupling to internals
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

  function renderKpis(kpis) {
    const keys = Object.keys(kpis);
    const box = $("qKpis");
    if (!keys.length) { box.classList.add("hidden"); return; }
    box.classList.remove("hidden");
    box.innerHTML = keys
      .map((k) => `<div class="kpi"><span class="k">${esc(k)}</span><span class="v">${esc(kpis[k])}</span></div>`)
      .join("");
  }

  async function handleRunQuantize() {
    if (state.running) return;
    const payload = quantizePayload();
    const errs = runQuantizePreflight(effectiveQuantizeState(), payload.src);
    if (errs.length) return;

    setGlobalRunning(true, "quantize");
    $("console").innerHTML = "";
    const kpis = {};
    renderKpis(kpis);
    state.lastLogTail = [];
    state.lastRunCmd = "";
    const t0 = performance.now();
    const tick = setInterval(() => {
      $("qElapsed").textContent = fmtDur((performance.now() - t0) / 1000);
    }, 500);

    updateProgressUI("q", { phase: "starting", i: 0, n: 0, pct: 0, label: "Launching CLI…" });
    appendLog("quantize", "── starting quantize.py", "sys");

    try {
      await api.runQuantize(payload, {
        onCmd: ({ argv }) => {
          state.lastRunCmd = (argv || []).join(" ");
          $("cmdpreview").textContent = state.lastRunCmd;
        },
        onProgress: (p) => updateProgressUI("q", p),
        onLog: (line) => {
          appendLog("quantize", line);
          state.lastLogTail.push(line);
          if (state.lastLogTail.length > 40) state.lastLogTail.shift();
          extractBuildKpis(line, kpis);
          renderKpis(kpis);
        },
        onDone: ({ exit_code }) => {
          const ok = exit_code === 0;
          $("qPhasePill").textContent = ok ? "completed" : `failed (${exit_code})`;
          $("qPhasePill").className = "pill " + (ok ? "ok" : "err");
          $("progfill").style.width = ok ? "100%" : $("progfill").style.width;
          $("progfill").className = "progfill " + (ok ? "ok" : "err");
          $("qEta").textContent = "0.0s";
          $("qSubWrap").classList.add("hidden");
          appendLog("quantize", `── exited with code ${exit_code}`, ok ? "ok" : "err");
          if (ok) {
            loadModels(); // refresh models list so new output checkpoint is immediately available for T2!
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
      });
    } catch (err) {
      appendLog("quantize", `error: ${err.message}`, "err");
      showErrorModal({ title: "Quantization request failed", errors: [err.message], cmd: state.lastRunCmd });
    } finally {
      clearInterval(tick);
      setGlobalRunning(false);
    }
  }

  // ---------------------------------------------------------------------------
  // Compare (T2) Workspace
  // ---------------------------------------------------------------------------
  async function loadSampleSpec(name) {
    if (!name) { $("t2SampleText").value = ""; $("sampleInfoHint").textContent = ""; return; }
    try {
      const txt = await api.getSample(name);
      $("t2SampleText").value = txt;
      updateSampleHint(txt);
    } catch (err) {
      $("t2SampleText").value = "";
      $("sampleInfoHint").textContent = "load error";
    }
  }

  function updateSampleHint(txt) {
    try {
      const obj = JSON.parse(txt);
      const n = (obj.samples || []).length;
      const steps = n ? obj.samples[0].steps : "?";
      const hasVae = Boolean(obj.vae && obj.vae.path);
      $("sampleInfoHint").textContent = `${n} sample(s) · ${steps} steps · ${hasVae ? "VAE ok" : "no VAE"}`;
    } catch (_) {
      $("sampleInfoHint").textContent = "invalid JSON";
    }
  }

  function t2Payload() {
    const ref = $("t2Ref").value;
    const cands = [...$("t2Cands").selectedOptions].map((o) => o.value);
    const p = {
      models: ref ? [ref, ...cands] : cands,
      input: $("t2Samples").value ? "webui/samples/" + $("t2Samples").value : "",
      pixels: $("t2Pixels").value || "final",
      images: $("t2Images").checked,
      images_steps: $("t2ImagesSteps").value || "auto",
      force: $("t2Force").checked,
    };
    const rn = $("t2RunName").value.trim();
    if (rn) p.run = rn;
    for (const [elId, key] of [["t2Steps", "steps"], ["t2Width", "width"], ["t2Height", "height"], ["t2Cfg", "cfg"], ["t2Seed", "seed"]]) {
      const v = $(elId).value.trim();
      if (v) p[key] = Number(v);
    }
    return p;
  }

  function updateT2UI() {
    const ref = $("t2Ref").value;
    const cands = [...$("t2Cands").selectedOptions].map((o) => o.value);
    $("t2CandCount").textContent = `${cands.length} selected`;
    $("t2ImagesSteps").disabled = !$("t2Images").checked;

    const errs = [];
    const warns = [];
    $("t2Ref").classList.remove("invalid");
    $("t2Cands").classList.remove("invalid");
    $("t2Samples").classList.remove("invalid");

    if (state.env && !state.env.comfyui) errs.push("T2 comparison requires --comfyui when starting server.py.");
    if (!ref) { errs.push("Select a reference model."); $("t2Ref").classList.add("invalid"); }
    if (!cands.length) { errs.push("Select at least one candidate model."); $("t2Cands").classList.add("invalid"); }
    if (ref && cands.includes(ref)) {
      errs.push("Reference model is also selected as a candidate — deselect it from candidates.");
      $("t2Cands").classList.add("invalid");
    }
    if (!$("t2Samples").value) { errs.push("Select a sample spec."); $("t2Samples").classList.add("invalid"); }
    if (($("t2Pixels").value !== "none" || $("t2Images").checked) && $("sampleInfoHint").textContent.includes("no VAE")) {
      warns.push("Selected sample spec has no 'vae' field — pixel metrics and image saving need a VAE.");
    }

    renderPreflight($("t2Preflight"), errs, warns, `Ready — 1 reference vs ${cands.length} candidate(s)`);
    $("t2Run").disabled = state.running || errs.length > 0;
    scheduleT2Preview();
    return errs;
  }

  let t2PreviewSeq = 0;
  let t2PreviewTimer = null;
  function scheduleT2Preview() {
    clearTimeout(t2PreviewTimer);
    t2PreviewTimer = setTimeout(async () => {
      const seq = ++t2PreviewSeq;
      try {
        const res = await api.previewT2(t2Payload());
        if (seq === t2PreviewSeq) $("t2cmdpreview").textContent = (res.argv || []).join(" ");
      } catch (err) {
        if (seq === t2PreviewSeq) $("t2cmdpreview").textContent = "(preview unavailable: " + err.message + ")";
      }
    }, 100);
  }

  async function handleRunT2() {
    if (state.running) return;
    if (updateT2UI().length) return;
    const payload = t2Payload();

    setGlobalRunning(true, "compare");
    $("t2console").innerHTML = "";
    $("t2DoneBanner").classList.add("hidden");
    state.lastLogTail = [];
    state.lastRunCmd = "";
    state.t2LastFinishedRun = null;

    const t0 = performance.now();
    const tick = setInterval(() => {
      $("t2Elapsed").textContent = fmtDur((performance.now() - t0) / 1000);
    }, 500);

    updateProgressUI("t2", { phase: "samples", i: 0, n: 0, pct: 0, label: "Loading ComfyUI & models…" });
    appendLog("compare", "── starting tools/compare_latents.py", "sys");

    try {
      await api.runT2(payload, {
        onCmd: ({ argv }) => {
          state.lastRunCmd = (argv || []).join(" ");
          $("t2cmdpreview").textContent = state.lastRunCmd;
        },
        onMeta: ({ run }) => {
          if (run) state.t2LastFinishedRun = run;
        },
        onProgress: (p) => updateProgressUI("t2", p),
        onLog: (line) => {
          appendLog("compare", line);
          state.lastLogTail.push(line);
          if (state.lastLogTail.length > 40) state.lastLogTail.shift();
        },
        onDone: async ({ exit_code, run }) => {
          const ok = exit_code === 0;
          const runName = run || state.t2LastFinishedRun;
          $("t2PhasePill").textContent = ok ? "completed" : `failed (${exit_code})`;
          $("t2PhasePill").className = "pill " + (ok ? "ok" : "err");
          $("t2progfill").style.width = ok ? "100%" : $("t2progfill").style.width;
          $("t2progfill").className = "progfill " + (ok ? "ok" : "err");
          $("t2Eta").textContent = "0.0s";
          $("t2SubWrap").classList.add("hidden");
          appendLog("compare", `── exited with code ${exit_code}`, ok ? "ok" : "err");
          if (ok) {
            await loadT2Runs();
            if (runName) {
              state.t2LastFinishedRun = runName;
              $("t2DoneText").textContent = `✓ Finished run: ${runName}`;
              $("t2DoneBanner").classList.remove("hidden");
            }
          } else {
            const errLines = state.lastLogTail.filter((l) => /^error:|Error:|Traceback/i.test(l));
            showErrorModal({
              title: "Comparison (T2) failed",
              code: exit_code,
              errors: errLines.length ? errLines.slice(-6) : [`CLI exited with status ${exit_code}`],
              cmd: state.lastRunCmd,
              detail: state.lastLogTail.join("\n"),
            });
          }
        },
      });
    } catch (err) {
      appendLog("compare", `error: ${err.message}`, "err");
      showErrorModal({ title: "Comparison request failed", errors: [err.message], cmd: state.lastRunCmd });
    } finally {
      clearInterval(tick);
      setGlobalRunning(false);
    }
  }

  async function handleCancel() {
    try {
      await api.cancelRun();
      appendLog(state.runningKind || "quantize", "── cancel requested", "warn");
    } catch (err) {
      showErrorModal({ title: "Cancel failed", errors: [err.message] });
    }
  }

  // ---------------------------------------------------------------------------
  // Results & Visual A/B Compare Workspace
  // ---------------------------------------------------------------------------
  async function loadT2Runs() {
    try {
      state.runs = await api.listT2Runs();
    } catch (err) {
      state.runs = [];
      showErrorModal({ title: "Failed to load runs", errors: [err.message] });
    }
    $("badgeResults").textContent = String(state.runs.length);
    renderRunsList();
  }

  function renderRunsList() {
    const q = ($("runFilter").value || "").trim().toLowerCase();
    const list = q ? state.runs.filter((r) => r.name.toLowerCase().includes(q)) : state.runs;
    const box = $("runsList");
    if (!list.length) {
      box.innerHTML = `<div class="muted">${state.runs.length ? "No runs match filter." : "No comparison runs yet."}</div>`;
      return;
    }
    box.innerHTML = list.map((r) => {
      const active = r.name === state.selectedRun ? " active" : "";
      const bestSnr = (r.summary || []).reduce((m, s) => (!isNil(s.snr_db) && s.snr_db > m ? s.snr_db : m), -Infinity);
      const bestLp = (r.pixel_summary || []).reduce((m, s) => (!isNil(s.px_lpips) && s.px_lpips < m ? s.px_lpips : m), Infinity);
      const pills = [];
      if (r.has_images) pills.push(`<span class="pill accent">img</span>`);
      if (Number.isFinite(bestLp)) pills.push(`<span class="pill ok">LP ${fix(bestLp, 3)}</span>`);
      if (Number.isFinite(bestSnr)) pills.push(`<span class="pill">SNR ${fix(bestSnr, 1)}</span>`);
      return `<div class="run-item${active}" data-run="${esc(r.name)}">
        <div class="run-name">${esc(r.name)}</div>
        <div class="run-meta">${esc(r.created || "")} · ${r.sample_count || 0}s · ${(r.models || []).length}m</div>
        ${pills.length ? `<div class="pills">${pills.join("")}</div>` : ""}
      </div>`;
    }).join("");
    box.querySelectorAll(".run-item").forEach((el) => {
      el.addEventListener("click", () => selectT2Run(el.dataset.run));
    });
  }

  async function selectT2Run(name) {
    state.selectedRun = name;
    renderRunsList();
    $("resultsEmpty").classList.add("hidden");
    $("resultsContent").classList.remove("hidden");
    $("resTitle").textContent = name;
    $("resTablesCard").innerHTML = `<div class="muted">Loading ${esc(name)}…</div>`;
    try {
      const res = await api.getT2Result(name);
      state.selectedResult = res;
      renderResultsDashboard(name, res);
      setupABViewer(name, res);
    } catch (err) {
      $("resTablesCard").innerHTML = `<div class="muted" style="color:var(--err)">${esc(err.message)}</div>`;
      showErrorModal({ title: "Failed to load run result", errors: [err.message] });
    }
  }

  function renderResultsDashboard(name, res) {
    const pills = [
      `<span class="pill accent">ref: ${esc(res.reference || "?")}</span>`,
      `<span class="pill">${(res.samples || []).length} samples</span>`,
    ];
    if (res.created) pills.push(`<span class="pill">${esc(res.created)}</span>`);
    if (res.sampling_sec_per_img && Object.keys(res.sampling_sec_per_img).length) {
      const refSec = res.sampling_sec_per_img[res.reference];
      if (refSec) pills.push(`<span class="pill cyan">ref ${fix(refSec, 2)} s/img</span>`);
    }
    $("resMetaPills").innerHTML = pills.join("");

    let h = "";

    // 1. Pixel Perceptual Summary (matches docs/evaluation.md reading order)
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

      h += `<div class="section-title" style="margin-top:0"><span>1 · Pixel Perceptual Quality (final step)</span><span class="hint">green = best in column</span></div>`;
      h += `<div class="tbl-wrap"><table class="tbl"><thead><tr><th>model</th>` +
        pxCols.map((c) => `<th>${c.lbl}</th>`).join("") + `</tr></thead><tbody>`;
      for (const row of pxSum) {
        h += `<tr class="click" data-pick-b="${esc(row.model)}"><td><strong>${esc(row.model)}</strong></td>`;
        for (const c of pxCols) {
          const v = row[c.k];
          let cls = "num";
          if (!isNil(v) && best[c.k] !== undefined && Math.abs(v - best[c.k]) < 1e-9) cls += " best";
          else if (c.k === "px_lpips_patch" && !isNil(v) && v >= 0.45) cls += " bad";
          h += `<td class="${cls}">${fix(v, c.d)}</td>`;
        }
        h += `</tr>`;
      }
      h += `</tbody></table></div>`;
    }

    // 2. Paired Head-to-Head vs Baseline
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
        h += `<tr><td><strong>${esc(item.model)}</strong></td>` +
          fmtPair(m, "snr_db", 2, " dB") +
          fmtPair(m, "px_lpips", 4) +
          fmtPair(m, "px_lpips_patch", 4) +
          fmtPair(m, "px_dists", 4) +
          fmtPair(m, "px_ms_ssim", 4) + `</tr>`;
      }
      h += `</tbody></table></div>`;
    }

    // 3. Final Latent Summary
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

      const secMap = res.sampling_sec_per_img || {};
      const refSec = secMap[res.reference];

      h += `<div class="section-title"><span>3 · Latent Fidelity (final step)</span></div>`;
      h += `<div class="tbl-wrap"><table class="tbl"><thead><tr><th>model</th>` +
        latCols.map((c) => `<th>${c.lbl}</th>`).join("") +
        (Object.keys(secMap).length ? `<th>s/img</th>` : "") + `</tr></thead><tbody>`;
      for (const row of sum) {
        h += `<tr class="click" data-pick-b="${esc(row.model)}"><td><strong>${esc(row.model)}</strong></td>`;
        for (const c of latCols) {
          const v = row[c.k];
          let cls = "num";
          if (c.k === "var_ratio" && !isNil(v) && Math.abs(v - 1.0) > 0.03) cls += " bad";
          h += `<td class="${cls}">${c.fmt(v)}</td>`;
        }
        if (Object.keys(secMap).length) {
          const sec = secMap[row.model];
          const spd = sec && refSec ? ` (${fix(refSec / sec, 2)}×)` : "";
          h += `<td class="num">${isNil(sec) ? "–" : fix(sec, 2) + spd}</td>`;
        }
        h += `</tr>`;
      }
      h += `</tbody></table></div>`;
    }

    // 4. Collapsible per-sample breakdown (click any row to jump A/B viewer there!)
    const finalRows = res.final_rows || res.rows || [];
    const pxRows = res.pixel_rows || [];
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
      h += `<details class="drawer" style="margin-top:8px"><summary>Per-sample metrics (${merged.length} rows — click a row to inspect in A/B viewer)</summary><div class="drawer-body tbl-wrap">`;
      h += `<table class="tbl"><thead><tr><th>model</th><th>sample</th><th>snr</th><th>lpips</th><th>patch_lp</th><th>dists</th><th>ms_ssim</th><th>psnr</th></tr></thead><tbody>`;
      for (const r of merged) {
        h += `<tr class="click" data-jump-model="${esc(r.model)}" data-jump-sample="${esc(r.sample)}">
          <td>${esc(r.model)}</td><td>${esc(r.sample)}</td>
          <td class="num">${fix(r.snr_db, 2)}</td>
          <td class="num">${fix(r.px_lpips, 4)}</td>
          <td class="num${!isNil(r.px_lpips_patch) && r.px_lpips_patch >= 0.45 ? " bad" : ""}">${fix(r.px_lpips_patch, 4)}</td>
          <td class="num">${fix(r.px_dists, 4)}</td>
          <td class="num">${fix(r.px_ms_ssim, 4)}</td>
          <td class="num">${fix(r.px_psnr, 2)}</td>
        </tr>`;
      }
      h += `</tbody></table></div></details>`;
    }

    $("resTablesCard").innerHTML = h || `<div class="muted">No metric tables found in result JSON.</div>`;

    // Clicking any model row switches Model B in A/B viewer; clicking per-sample row jumps directly there!
    $("resTablesCard").querySelectorAll("tr[data-pick-b]").forEach((tr) => {
      tr.addEventListener("click", () => {
        const m = tr.dataset.pickB;
        if ([...$("abModelB").options].some((o) => o.value === m)) {
          $("abModelB").value = m;
          state.ab.modelB = m;
          renderABStage();
        }
      });
    });
    $("resTablesCard").querySelectorAll("tr[data-jump-sample]").forEach((tr) => {
      tr.addEventListener("click", () => {
        const m = tr.dataset.jumpModel;
        const s = tr.dataset.jumpSample;
        if ([...$("abModelB").options].some((o) => o.value === m)) { $("abModelB").value = m; state.ab.modelB = m; }
        if ([...$("abSample").options].some((o) => o.value === s)) { $("abSample").value = s; state.ab.sample = s; }
        renderABStage();
        $("abSection").scrollIntoView({ behavior: "smooth", block: "nearest" });
      });
    });
  }

  // ---------------------------------------------------------------------------
  // Interactive A/B Split-Slider + 5x Diff Heatmap + Metric HUD
  // ---------------------------------------------------------------------------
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

  function setupABViewer(runName, res) {
    const imgs = res.images || {};
    const imgModels = Object.keys(imgs).filter((m) => Object.keys(imgs[m] || {}).length > 0);
    if (imgModels.length < 2) {
      $("abSection").classList.add("hidden");
      return;
    }
    $("abSection").classList.remove("hidden");

    const ref = res.reference && imgModels.includes(res.reference) ? res.reference : imgModels[0];
    const orderedModels = [ref, ...imgModels.filter((m) => m !== ref).sort()];
    fillSelectOptions($("abModelA"), orderedModels, { preserveValue: false });
    fillSelectOptions($("abModelB"), orderedModels, { preserveValue: false });
    $("abModelA").value = ref;
    $("abModelB").value = orderedModels[1] || ref;
    state.ab.modelA = $("abModelA").value;
    state.ab.modelB = $("abModelB").value;

    // Collect available steps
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
    renderABStage();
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

  function findImageFile(res, model, sample, step) {
    const files = ((res.images || {})[model] || {})[sample] || [];
    if (!files.length) return null;
    const exact = files.find((f) => stepOf(f) === Number(step));
    return exact || files[files.length - 1];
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

    // Compact HUD overlay string
    const hudParts = [];
    const primary = infoB || infoA;
    const primaryName = infoB ? mB : mA;
    if (primary) {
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
    const hudHtml = hudParts.join("");
    for (const id of ["abHud", "abSideHud", "abDiffHud"]) {
      $(id).innerHTML = hudHtml;
      $(id).classList.toggle("hidden", !showHud);
    }

    // Side detail metric card (supports Ref vs Cand AND Cand A vs Cand B delta!)
    const rows = [
      ["SNR (dB)", "lat", "snr_db", 2, true],
      ["LPIPS ↓", "px", "px_lpips", 4, false],
      ["Patch LPIPS ↓", "px", "px_lpips_patch", 4, false],
      ["DISTS ↓", "px", "px_dists", 4, false],
      ["MS-SSIM ↑", "px", "px_ms_ssim", 4, true],
      ["PSNR (dB) ↑", "px", "px_psnr", 2, true],
      ["Cosine ↑", "lat", "cos", 5, true],
      ["Var Ratio", "lat", "var_ratio", 3, null],
    ];
    let card = `<div style="font-weight:700;color:var(--text-strong);margin-bottom:5px;word-break:break-all">${esc(sample)} · step ${esc(step)}</div>`;
    if (!isARef && !isBRef && mA !== mB) {
      card += `<div class="muted" style="font-size:10px;margin-bottom:5px">A: ${esc(mA)}<br>B: ${esc(mB)}</div>`;
      for (const [label, src, key, d, hi] of rows) {
        const va = infoA && infoA[src] ? infoA[src][key] : null;
        const vb = infoB && infoB[src] ? infoB[src][key] : null;
        if (isNil(va) && isNil(vb)) continue;
        let deltaStr = "";
        if (!isNil(va) && !isNil(vb)) {
          const diff = Number(vb) - Number(va);
          const better = hi === null ? null : (hi ? diff > 0 : diff < 0);
          const col = better === null ? "var(--muted)" : (better ? "var(--ok)" : "var(--err)");
          deltaStr = `<span style="color:${col}"> (${diff >= 0 ? "+" : ""}${fix(diff, d)})</span>`;
        }
        card += `<div class="ab-metric-row"><span class="mk">${label}</span><span class="mv">${fix(vb, d)}${deltaStr}</span></div>`;
      }
    } else {
      card += `<div class="muted" style="font-size:10px;margin-bottom:5px">${esc(primaryName)} vs ${esc(ref)}</div>`;
      for (const [label, src, key, d] of rows) {
        const v = primary && primary[src] ? primary[src][key] : null;
        if (isNil(v)) continue;
        card += `<div class="ab-metric-row"><span class="mk">${label}</span><span class="mv">${fix(v, d)}</span></div>`;
      }
    }
    const promptObj = (res.samples || []).find((s) => s.name === sample);
    if (promptObj && promptObj.prompt) {
      card += `<div style="margin-top:7px;padding-top:6px;border-top:1px solid var(--border);font:10px/1.4 var(--sans);color:var(--muted);max-height:95px;overflow:auto">${esc(promptObj.prompt)}</div>`;
    }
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

  function applyABZoom() {
    const z = state.ab.zoom;
    for (const el of [$("abSplitCanvas"), $("abDiffWrap")]) {
      el.classList.toggle("zoom-100", z !== "fit");
      el.style.transform = z === "200" ? "scale(2)" : "";
      el.style.transformOrigin = "top left";
    }
    $("abZoomFit").classList.toggle("active-toggle", z === "fit");
    $("abZoom100").classList.toggle("active-toggle", z === "100");
    $("abZoom200").classList.toggle("active-toggle", z === "200");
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
    const urlA = fA ? api.t2ImageUrl(run, fA) : "";
    const urlB = fB ? api.t2ImageUrl(run, fB) : "";

    const mode = state.ab.mode;
    $("abModeSplit").classList.toggle("active-toggle", mode === "split");
    $("abModeSide").classList.toggle("active-toggle", mode === "side");
    $("abModeDiff").classList.toggle("active-toggle", mode === "diff");
    $("abSplitCanvas").classList.toggle("hidden", mode !== "split");
    $("abSideGrid").classList.toggle("hidden", mode !== "side");
    $("abDiffWrap").classList.toggle("hidden", mode !== "diff");
    $("abSliderControls").classList.toggle("hidden", mode !== "split");

    $("abTagA").textContent = `A: ${mA}`;
    $("abTagB").textContent = `B: ${mB}`;
    $("abSideTagA").textContent = `A: ${mA}`;
    $("abSideTagB").textContent = `B: ${mB}`;
    $("abDiffTag").textContent = `5× |${mA} − ${mB}|`;

    const imgA = $("abImgA");
    const imgB = $("abImgB");
    if (urlA) { imgA.src = urlA; $("abSideImgA").src = urlA; }
    if (urlB) { imgB.src = urlB; $("abSideImgB").src = urlB; }
    applySplitPosition(state.ab.splitPct);
    applyABZoom();
    renderABHudAndCard(res, mA, mB, sample, step);

    if (mode === "diff" && urlA && urlB) {
      const ready = () => {
        if (imgA.complete && imgB.complete && imgA.naturalWidth && imgB.naturalWidth) {
          render5xDiffCanvas(imgA, imgB);
        }
      };
      imgA.onload = ready;
      imgB.onload = ready;
      ready();
    }
  }

  function initABControls() {
    const canvas = $("abSplitCanvas");
    const setFromClientX = (clientX) => {
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0) return;
      applySplitPosition(((clientX - rect.left) / rect.width) * 100);
    };
    canvas.addEventListener("pointerdown", (e) => {
      if (state.ab.mode !== "split") return;
      state.ab.dragging = true;
      canvas.setPointerCapture(e.pointerId);
      setFromClientX(e.clientX);
    });
    canvas.addEventListener("pointermove", (e) => {
      if (state.ab.dragging) setFromClientX(e.clientX);
    });
    canvas.addEventListener("pointerup", () => { state.ab.dragging = false; });
    canvas.addEventListener("pointercancel", () => { state.ab.dragging = false; });

    $("abRange").addEventListener("input", (e) => applySplitPosition(Number(e.target.value)));
    $("abSortBy").addEventListener("change", () => { refreshABSampleSelect(); renderABStage(); });
    for (const id of ["abSample", "abModelA", "abModelB", "abStep", "abHudToggle"]) {
      $(id).addEventListener("change", renderABStage);
    }
    const stepSample = (delta) => {
      const sel = $("abSample");
      if (!sel.options.length) return;
      const next = (sel.selectedIndex + delta + sel.options.length) % sel.options.length;
      sel.selectedIndex = next;
      renderABStage();
    };
    $("abPrevSample").addEventListener("click", () => stepSample(-1));
    $("abNextSample").addEventListener("click", () => stepSample(1));
    document.addEventListener("keydown", (e) => {
      if (state.view !== "results" || $("abSection").classList.contains("hidden")) return;
      if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
      if (e.key === "ArrowLeft") stepSample(-1);
      else if (e.key === "ArrowRight") stepSample(1);
    });

    $("abModeSplit").addEventListener("click", () => { state.ab.mode = "split"; renderABStage(); });
    $("abModeSide").addEventListener("click", () => { state.ab.mode = "side"; renderABStage(); });
    $("abModeDiff").addEventListener("click", () => { state.ab.mode = "diff"; renderABStage(); });
    $("abZoomFit").addEventListener("click", () => { state.ab.zoom = "fit"; applyABZoom(); });
    $("abZoom100").addEventListener("click", () => { state.ab.zoom = "100"; applyABZoom(); });
    $("abZoom200").addEventListener("click", () => { state.ab.zoom = "200"; applyABZoom(); });
  }

  // ---------------------------------------------------------------------------
  // Event Binding & Boot
  // ---------------------------------------------------------------------------
  function bindEvents() {
    bindConsoleScroll($("console"), "quantize");
    bindConsoleScroll($("t2console"), "compare");

    // Quantize config actions
    $("config").addEventListener("change", async () => {
      await loadConfig($("config").value);
      await loadModels();
    });
    $("configText").addEventListener("input", () => {
      state.cfgDirty = true;
      $("cfgDirtyHint").textContent = "• unsaved";
      scheduleInspect();
    });
    $("reloadCfg").addEventListener("click", () => loadConfig($("config").value));
    $("saveCfg").addEventListener("click", async () => {
      try {
        const res = await api.saveConfig($("config").value, $("configText").value);
        state.cfgDirty = false;
        $("cfgDirtyHint").textContent = "saved";
        appendLog("quantize", `saved ${res.path}`, "ok");
        await loadModels();
        await inspectConfigText($("config").value, $("configText").value);
      } catch (err) {
        showErrorModal({ title: "Save config failed", errors: [err.message] });
      }
    });
    $("saveAsCfg").addEventListener("click", async () => {
      const suggested = $("config").value || "custom.yaml";
      const name = window.prompt("Save config under configs/ as (.yaml / .json):", suggested);
      if (!name) return;
      try {
        const res = await api.saveConfig(name.trim(), $("configText").value);
        state.cfgDirty = false;
        $("cfgDirtyHint").textContent = "saved";
        const configs = await api.listFiles("config");
        fillSelectOptions($("config"), configs, { preserveValue: false });
        $("config").value = res.name;
        appendLog("quantize", `saved ${res.path}`, "ok");
        await loadModels();
        await inspectConfigText(res.name, $("configText").value);
      } catch (err) {
        showErrorModal({ title: "Save As failed", errors: [err.message] });
      }
    });

    // Quantize form live reactivity
    $("modelFilter").addEventListener("input", renderModelSelects);
    $("t2ModelFilter").addEventListener("input", renderModelSelects);
    $("refreshModels").addEventListener("click", loadModels);
    $("t2RefreshModels").addEventListener("click", loadModels);
    $("autoDst").addEventListener("click", suggestOutputPath);

    for (const id of [
      "models", "dst", "calibrateOnly", "algorithm", "scale", "calibAuto", "calibMode",
      "computeDtype", "hessianDir", "hessianDtype", "calibGroups", "perBlock", "actorder",
      "calibSteps", "calibRes", "calibPrompts", "metrics", "downcast", "failUnder",
      "requantize", "verify", "test", "quiet", "verbose",
    ]) {
      $(id).addEventListener("input", updateQuantizeUI);
      $(id).addEventListener("change", updateQuantizeUI);
    }

    $("validate").addEventListener("click", handleValidate);
    $("run").addEventListener("click", handleRunQuantize);
    $("cancel").addEventListener("click", handleCancel);

    // Compare (T2) form reactivity
    $("t2Samples").addEventListener("change", async () => {
      await loadSampleSpec($("t2Samples").value);
      updateT2UI();
    });
    $("t2SampleText").addEventListener("input", () => {
      updateSampleHint($("t2SampleText").value);
      updateT2UI();
    });
    $("saveSample").addEventListener("click", async () => {
      try {
        const res = await api.saveSample($("t2Samples").value, $("t2SampleText").value);
        appendLog("compare", `saved sample spec ${res.name}`, "ok");
      } catch (err) {
        showErrorModal({ title: "Save sample spec failed", errors: [err.message] });
      }
    });
    $("saveAsSample").addEventListener("click", async () => {
      const name = window.prompt("Save sample spec under webui/samples/ as (.json):", $("t2Samples").value || "eval.json");
      if (!name) return;
      try {
        const res = await api.saveSample(name.trim(), $("t2SampleText").value);
        const specs = await api.listFiles("samples");
        fillSelectOptions($("t2Samples"), specs, { preserveValue: false });
        $("t2Samples").value = res.name;
        appendLog("compare", `saved sample spec ${res.name}`, "ok");
        updateT2UI();
      } catch (err) {
        showErrorModal({ title: "Save As sample spec failed", errors: [err.message] });
      }
    });

    for (const id of [
      "t2Ref", "t2Cands", "t2Pixels", "t2Images", "t2ImagesSteps",
      "t2RunName", "t2Steps", "t2Width", "t2Height", "t2Cfg", "t2Seed", "t2Force",
    ]) {
      $(id).addEventListener("input", updateT2UI);
      $(id).addEventListener("change", updateT2UI);
    }
    $("t2Run").addEventListener("click", handleRunT2);
    $("t2Cancel").addEventListener("click", handleCancel);
    $("t2OpenResultBtn").addEventListener("click", () => {
      showView("results");
      if (state.t2LastFinishedRun) selectT2Run(state.t2LastFinishedRun);
    });

    // Results actions
    $("refreshRuns").addEventListener("click", loadT2Runs);
    $("runFilter").addEventListener("input", renderRunsList);
    initABControls();
  }

  // Boot
  initTheme();
  initModal();
  initNav();
  bindEvents();
  loadEnv();
  loadT2Runs();
})();
