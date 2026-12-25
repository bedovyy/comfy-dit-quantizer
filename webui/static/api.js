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

function postJSON(url, body, extra = {}) {
  return requestJSON(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
    ...extra,
  });
}

function parseSSEFrame(frame) {
  let ev = "message";
  let id = null;
  const lines = [];
  for (const line of frame.split("\n")) {
    if (line.startsWith(":")) continue; // SSE comment / keepalive
    if (line.startsWith("id:")) id = Number(line.slice(3).trim());
    else if (line.startsWith("event:")) ev = line.slice(6).trim();
    else if (line.startsWith("data:")) lines.push(line.slice(5).replace(/^ /, ""));
  }
  const text = lines.join("\n");
  let data = null;
  try { data = JSON.parse(text); } catch (_) {}
  return { id, ev, text, data };
}

async function consumeSSE(res, handlers = {}) {
  if (!res.ok) {
    const j = await res.json().catch(() => ({}));
    throw new ApiError(res.status, j.error || `Request failed (${res.status})`, j);
  }
  if (!res.body) {
    throw new ApiError(500, "Streaming response body unavailable");
  }
  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let idx;
    while ((idx = buf.indexOf("\n\n")) >= 0) {
      const raw = buf.slice(0, idx);
      buf = buf.slice(idx + 2);
      if (!raw.trim()) continue;
      const { id, ev, text, data } = parseSSEFrame(raw);
      if (!linesPresent(ev, text, data)) continue;
      if (handlers.onSeq && Number.isFinite(id)) handlers.onSeq(id);
      if (ev === "cmd" && handlers.onCmd) handlers.onCmd(data || {});
      else if (ev === "meta" && handlers.onMeta) handlers.onMeta(data || {});
      else if (ev === "progress" && handlers.onProgress) handlers.onProgress(data || {});
      else if (ev === "log" && handlers.onLog) handlers.onLog(data !== null ? String(data) : text);
      else if (ev === "done" && handlers.onDone) handlers.onDone(data || {});
    }
  }
}

function linesPresent(ev, text, data) {
  return Boolean(text || data !== null || ev !== "message");
}

async function streamPost(url, payload, handlers = {}) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload || {}),
  });
  return consumeSSE(res, handlers);
}

async function streamGet(url, handlers = {}) {
  const res = await fetch(url);
  return consumeSSE(res, handlers);
}

export const api = {
  ApiError,
  getEnv: () => requestJSON("/api/env"),
  getSchema: () => requestJSON("/api/schema"),
  getJobStatus: () => requestJSON("/api/job/status"),
  streamJob: (afterSeq = 0, handlers = {}) =>
    streamGet(`/api/job/stream?after=${encodeURIComponent(String(afterSeq || 0))}`, handlers),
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
  dumpConfig: (raw, format = "yaml") => postJSON("/api/config/dump", { raw, format }),
  checkDst: (dst) => postJSON("/api/check-dst", { dst }),
  getModelHints: (models) => postJSON("/api/model-hints", { models }),
  getModelLayers: (model, config = "") => postJSON("/api/model/layers", { model, config }),
  inspectModels: (payload, opts = {}) => postJSON("/api/model-compare/inspect", payload, opts),
  runWeightCompare: (payload) => postJSON("/api/model-compare/weights", payload),
  weightCompareResult: (id) => requestJSON("/api/model-compare/weights/result?id=" + encodeURIComponent(id)),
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
  runQuantize: (payload, handlers) => streamPost("/api/run", payload, handlers),
  previewCompare: (payload) => postJSON("/api/compare/preview", payload),
  detectLoaders: (models) => postJSON("/api/compare/detect-loaders", { models }),
  runCompare: (payload, handlers) => streamPost("/api/compare", payload, handlers),
  cancelRun: () => postJSON("/api/cancel", {}),
  listCompareRuns: () => requestJSON("/api/compare/runs"),
  getCompareResult: (name) => requestJSON("/api/compare/result?name=" + encodeURIComponent(name)),
  previewDeleteCompareRuns: (names) => postJSON("/api/compare/delete-preview", { names }),
  deleteCompareRuns: (names, { deleteOrphans = false } = {}) =>
    postJSON("/api/compare/delete", { names, delete_orphans: Boolean(deleteOrphans) }),
  compareImageUrl: (run, file) =>
    `/api/compare/image?run=${encodeURIComponent(run)}&file=${encodeURIComponent(file)}`,
};
