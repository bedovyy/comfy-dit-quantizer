/**
 * Single frontend-to-backend API adapter (ES module).
 *
 * Keeps all HTTP endpoints, payload shapes, error normalization, and SSE frame
 * decoding in one module so UI modules stay decoupled from transport details.
 */

export class ApiError extends Error {
  constructor(status, message, detail = null) {
    super(message || `HTTP ${status}`);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function requestJSON(url, options = {}) {
  const res = await fetch(url, options);
  let data = null;
  const ct = res.headers.get("Content-Type") || "";
  if (ct.includes("application/json")) {
    data = await res.json().catch(() => null);
  } else {
    const txt = await res.text().catch(() => "");
    try { data = JSON.parse(txt); } catch (_) { data = { error: txt }; }
  }
  if (!res.ok) {
    const msg = (data && (data.error || (Array.isArray(data.errors) ? data.errors.join("\n") : null)))
      || `${url} failed (${res.status})`;
    throw new ApiError(res.status, msg, data);
  }
  return data;
}

async function requestText(url) {
  const res = await fetch(url);
  const txt = await res.text();
  if (!res.ok) {
    let msg = `${url} failed (${res.status})`;
    try { const j = JSON.parse(txt); if (j.error) msg = j.error; } catch (_) {}
    throw new ApiError(res.status, msg, txt);
  }
  return txt;
}

async function postBlob(url, body, extra = {}) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
    ...extra,
  });
  if (!res.ok) {
    const ct = res.headers.get("Content-Type") || "";
    let data = null;
    if (ct.includes("application/json")) {
      data = await res.json().catch(() => null);
    } else {
      const txt = await res.text().catch(() => "");
      try { data = JSON.parse(txt); } catch (_) { data = { error: txt }; }
    }
    const msg = (data && (data.error || (Array.isArray(data.errors) ? data.errors.join("\n") : null)))
      || `${url} failed (${res.status})`;
    throw new ApiError(res.status, msg, data);
  }
  const blob = await res.blob();
  const disp = res.headers.get("Content-Disposition") || "";
  const m = disp.match(/filename="([^"]+)"/i);
  return { blob, filename: m ? m[1] : null };
}

function postJSON(url, body, extra = {}) {
  return requestJSON(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
    ...extra,
  });
}

function parseEventData(raw) {
  try {
    return JSON.parse(raw);
  } catch (_) {
    return null;
  }
}

/**
 * Subscribe to a server job stream via standard browser `EventSource`
 * (automatic `Last-Event-ID` reconnect on transient disconnects).
 */
function streamJobEventSource(afterSeq = 0, handlers = {}, { jobId = null } = {}) {
  const qs = new URLSearchParams({ after: String(afterSeq || 0) });
  if (jobId != null) qs.set("id", String(jobId));
  const url = `/api/job/stream?${qs.toString()}`;
  return new Promise((resolve, reject) => {
    const es = new EventSource(url);
    let finished = false;
    const trackSeq = (ev) => {
      if (handlers.onSeq && ev.lastEventId) {
        const id = Number(ev.lastEventId);
        if (Number.isFinite(id)) handlers.onSeq(id);
      }
    };
    es.addEventListener("cmd", (ev) => {
      trackSeq(ev);
      if (handlers.onCmd) handlers.onCmd(parseEventData(ev.data) || {});
    });
    es.addEventListener("meta", (ev) => {
      trackSeq(ev);
      if (handlers.onMeta) handlers.onMeta(parseEventData(ev.data) || {});
    });
    es.addEventListener("progress", (ev) => {
      trackSeq(ev);
      if (handlers.onProgress) handlers.onProgress(parseEventData(ev.data) || {});
    });
    es.addEventListener("log", (ev) => {
      trackSeq(ev);
      if (handlers.onLog) {
        const parsed = parseEventData(ev.data);
        handlers.onLog(parsed !== null ? String(parsed) : String(ev.data ?? ""), false);
      }
    });
    es.addEventListener("log_replace", (ev) => {
      trackSeq(ev);
      if (handlers.onLog) {
        const parsed = parseEventData(ev.data);
        handlers.onLog(parsed !== null ? String(parsed) : String(ev.data ?? ""), true);
      }
    });
    es.addEventListener("done", (ev) => {
      trackSeq(ev);
      finished = true;
      es.close();
      const data = parseEventData(ev.data) || {};
      Promise.resolve(handlers.onDone ? handlers.onDone(data) : undefined).then(
        () => resolve(data),
        (err) => reject(err)
      );
    });
    es.onerror = () => {
      if (finished) return;
      // When the server permanently rejects (e.g. 404/500), EventSource transitions to CLOSED.
      if (es.readyState === EventSource.CLOSED) {
        finished = true;
        es.close();
        reject(new ApiError(0, "Job stream closed unexpectedly"));
      }
    };
  });
}

async function startAndStreamJob(url, payload, handlers = {}) {
  const started = await postJSON(url, payload);
  const jobId = started && started.job && started.job.id != null ? started.job.id : null;
  return streamJobEventSource(0, handlers, { jobId });
}

export const api = {
  ApiError,
  getEnv: () => requestJSON("/api/env"),
  getModelAssets: () => requestJSON("/api/model-assets"),
  getSchema: () => requestJSON("/api/schema"),
  getJobStatus: () => requestJSON("/api/job/status"),
  streamJob: (afterSeq = 0, handlers = {}, opts = {}) => streamJobEventSource(afterSeq, handlers, opts),
  listFiles: (kind, config = "", refresh = false) => {
    const qs = new URLSearchParams({ kind });
    if (config) qs.set("config", config);
    if (refresh) qs.set("refresh", "1");
    return requestJSON("/api/files?" + qs.toString());
  },
  refreshFiles: () => postJSON("/api/files/refresh", {}),
  getConfig: (name) => requestText("/api/config?name=" + encodeURIComponent(name)),
  saveConfig: (name, text) => postJSON("/api/config", { name, text }),
  inspectConfig: (opts) => postJSON("/api/config/inspect", opts),
  dumpConfig: (raw, format = "yaml", opts = {}) => postJSON("/api/config/dump", { raw, format, ...opts }),
  checkDst: (dst) => postJSON("/api/check-dst", { dst }),
  getModelHints: (models) => postJSON("/api/model-hints", { models }),
  getModelLayers: (model, config = "") => postJSON("/api/model/layers", { model, config }),
  inspectModels: (payload, opts = {}) => postJSON("/api/model-compare/inspect", payload, opts),
  runWeightCompare: (payload) => postJSON("/api/model-compare/weights", payload),
  weightCompareResult: (id) => requestJSON("/api/model-compare/weights/result?id=" + encodeURIComponent(id)),
  inspectPatch: (payload, opts = {}) => postJSON("/api/patch/inspect", payload, opts),
  previewPatch: (payload, opts = {}) => postJSON("/api/patch/preview", payload, opts),
  runPatch: (payload, handlers) => startAndStreamJob("/api/patch/run", payload, handlers),
  listHessians: () => requestJSON("/api/hessians"),
  checkHessianCache: (payload) => postJSON("/api/hessians/check", payload),
  deleteHessians: ({ names = [], all = false }) => postJSON("/api/hessians/delete", { names, all }),
  listCompareCache: () => requestJSON("/api/compare-cache"),
  deleteCompareCache: ({ shas = [], pruneUnused = false } = {}) =>
    postJSON("/api/compare-cache/delete", { shas, prune_unused: Boolean(pruneUnused) }),
  getPrompt: (name) => requestText("/api/prompt?name=" + encodeURIComponent(name)),
  savePrompt: (name, text) => postJSON("/api/prompt", { name, text }),
  getSample: (name) => requestText("/api/sample?name=" + encodeURIComponent(name)),
  saveSample: (name, text) => postJSON("/api/sample", { name, text }),
  renameUserFile: (kind, from, to) => postJSON("/api/user-file/rename", { kind, from, to }),
  deleteUserFile: (kind, name) => postJSON("/api/user-file/delete", { kind, name }),
  previewQuantize: (payload) => postJSON("/api/preview", payload),
  validateQuantize: (payload) => postJSON("/api/validate", payload),
  runQuantize: (payload, handlers) => startAndStreamJob("/api/run", payload, handlers),
  runPlan: (payload, handlers) => startAndStreamJob("/api/plan", payload, handlers),
  getPlanResult: (id) => requestJSON("/api/plan/result?id=" + encodeURIComponent(id)),
  previewCompare: (payload) => postJSON("/api/compare/preview", payload),
  detectLoaders: (models) => postJSON("/api/compare/detect-loaders", { models }),
  runCompare: (payload, handlers) => startAndStreamJob("/api/compare", payload, handlers),
  cancelRun: () => postJSON("/api/cancel", {}),
  listCompareRuns: () => requestJSON("/api/compare/runs"),
  getCompareResult: (name) => requestJSON("/api/compare/result?name=" + encodeURIComponent(name)),
  previewDeleteCompareRuns: (names) => postJSON("/api/compare/delete-preview", { names }),
  deleteCompareRuns: (names, { deleteOrphans = false } = {}) =>
    postJSON("/api/compare/delete", { names, delete_orphans: Boolean(deleteOrphans) }),
  exportCompareVideo: (payload) => postBlob("/api/compare/export-video", payload),
  compareImageUrl: (run, file) =>
    `/api/compare/image?run=${encodeURIComponent(run)}&file=${encodeURIComponent(file)}`,
};
