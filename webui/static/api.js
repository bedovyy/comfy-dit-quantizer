/**
 * Single frontend-to-backend API adapter (`window.DQApi`).
 *
 * Keeps all HTTP endpoints, payload shapes, error normalization, and SSE frame
 * decoding in one module so UI components in `app.js` stay completely decoupled
 * from transport and CLI details.
 */
(function (global) {
  "use strict";

  class ApiError extends Error {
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

  function postJSON(url, body) {
    return requestJSON(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    });
  }

  function parseSSEFrame(frame) {
    let ev = "message";
    const lines = [];
    for (const line of frame.split("\n")) {
      if (line.startsWith("event:")) ev = line.slice(6).trim();
      else if (line.startsWith("data:")) lines.push(line.slice(5).replace(/^ /, ""));
    }
    const text = lines.join("\n");
    let data = null;
    try { data = JSON.parse(text); } catch (_) {}
    return { ev, text, data };
  }

  async function streamPost(url, payload, handlers = {}) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload || {}),
    });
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
        const { ev, text, data } = parseSSEFrame(raw);
        if (ev === "cmd" && handlers.onCmd) handlers.onCmd(data || {});
        else if (ev === "meta" && handlers.onMeta) handlers.onMeta(data || {});
        else if (ev === "progress" && handlers.onProgress) handlers.onProgress(data || {});
        else if (ev === "log" && handlers.onLog) handlers.onLog(data !== null ? String(data) : text);
        else if (ev === "done" && handlers.onDone) handlers.onDone(data || {});
      }
    }
  }

  global.DQApi = {
    ApiError,
    getEnv: () => requestJSON("/api/env"),
    getSchema: () => requestJSON("/api/schema"),
    listFiles: (kind, config = "") => {
      const qs = new URLSearchParams({ kind });
      if (config) qs.set("config", config);
      return requestJSON("/api/files?" + qs.toString());
    },
    getConfig: (name) => requestText("/api/config?name=" + encodeURIComponent(name)),
    saveConfig: (name, text) => postJSON("/api/config", { name, text }),
    inspectConfig: (opts) => postJSON("/api/config/inspect", opts),
    getSample: (name) => requestText("/api/sample?name=" + encodeURIComponent(name)),
    saveSample: (name, text) => postJSON("/api/sample", { name, text }),
    previewQuantize: (payload) => postJSON("/api/preview", payload),
    validateQuantize: (payload) => postJSON("/api/validate", payload),
    runQuantize: (payload, handlers) => streamPost("/api/run", payload, handlers),
    previewT2: (payload) => postJSON("/api/t2/preview", payload),
    runT2: (payload, handlers) => streamPost("/api/t2", payload, handlers),
    cancelRun: () => postJSON("/api/cancel", {}),
    listT2Runs: () => requestJSON("/api/t2/runs"),
    getT2Result: (name) => requestJSON("/api/t2/result?name=" + encodeURIComponent(name)),
    t2ImageUrl: (run, file) =>
      `/api/t2/image?run=${encodeURIComponent(run)}&file=${encodeURIComponent(file)}`,
  };
})(window);
