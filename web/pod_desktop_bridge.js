(() => {
  "use strict";

  const BRIDGE_BASE = "/__rp_bridge";
  const POLL_INTERVAL_MS = 500;
  const MAX_WAIT_APP_MS = 60000;

  // Disable Electron's preload content-script link hijacker so Missing Models
  // links route through our pod downloader bridge rather than downloading locally.
  try {
    window.__comfyDesktop2Injected = true;
  } catch {}

  const realDesktop2 = window.__comfyDesktop2 || null;

  const progressListeners = new Set();

  function normalizeDownloadArgs(arg0, arg1, arg2, arg3) {
    if (arg0 && typeof arg0 === "object") {
      return {
        url: String(arg0.url || ""),
        savePath: String(arg0.savePath || arg0.path || ""),
        filename: String(arg0.filename || arg0.name || ""),
        directory: String(arg0.directory || arg0.folder || arg0.type || ""),
      };
    }
    return {
      url: String(arg0 || ""),
      savePath: String(arg1 || ""),
      filename: String(arg2 || ""),
      directory: String(arg3 || ""),
    };
  }

  function emitProgress(detail) {
    for (const cb of progressListeners) {
      try {
        cb(detail);
      } catch {}
    }
    try {
      window.dispatchEvent(new CustomEvent("rp:pod-download-progress", { detail }));
    } catch {}
  }

  async function podDownloadModel(arg0, arg1, arg2, arg3) {
    const reqPayload = normalizeDownloadArgs(arg0, arg1, arg2, arg3);
    const startRes = await fetch(`${BRIDGE_BASE}/pod_download/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(reqPayload),
    });
    const startData = await startRes.json().catch(() => ({}));
    if (!startRes.ok || !startData.ok) {
      const errMsg = startData.error || `Pod download start failed (HTTP ${startRes.status})`;
      throw new Error(errMsg);
    }

    const downloadId = startData.id || "";
    const targetName = startData.filename || reqPayload.filename || "";

    while (true) {
      await new Promise((r) => setTimeout(r, POLL_INTERVAL_MS));
      let stData = null;
      try {
        const q = downloadId ? `?ids=${encodeURIComponent(downloadId)}` : "";
        const stRes = await fetch(`${BRIDGE_BASE}/pod_download/status${q}`, { cache: "no-store" });
        if (stRes.ok) {
          stData = await stRes.json().catch(() => null);
        }
      } catch {
        continue;
      }

      const items = Array.isArray(stData?.items) ? stData.items : [];
      const match =
        items.find((it) => downloadId && it.id === downloadId) ||
        items.find((it) => targetName && (it.filename === targetName || (it.filename || "").endsWith(`/${targetName}`))) ||
        items[0];

      if (!match) {
        if (!stData?.active) {
          break;
        }
        continue;
      }

      emitProgress({
        id: match.id || downloadId,
        filename: match.filename || targetName,
        status: match.status,
        downloaded: Number(match.downloaded || 0),
        total: Number(match.total || 0),
        percent: Number(match.percent || 0),
      });

      const status = String(match.status || "").toLowerCase();
      if (status === "completed") {
        try {
          await window.app?.refreshComboInNodes?.();
        } catch {}
        return { ok: true, status: "completed", alreadyPresent: false, filename: match.filename || targetName };
      }
      if (status === "failed" || status === "cancelled" || status === "interrupted") {
        throw new Error(match.error || `Pod download ${status}`);
      }
    }

    try {
      await window.app?.refreshComboInNodes?.();
    } catch {}
    return { ok: true, status: "completed", filename: targetName };
  }

  async function podCancelDownload(arg) {
    const id = typeof arg === "string" ? arg : String(arg?.id || arg?.download_id || "");
    const res = await fetch(`${BRIDGE_BASE}/pod_download/cancel`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(id ? { download_id: id } : { cancel_all: true }),
    });
    return res.json().catch(() => ({ ok: res.ok }));
  }

  async function podGetDownloadState() {
    const res = await fetch(`${BRIDGE_BASE}/pod_download/status`, { cache: "no-store" });
    return res.json().catch(() => ({ ok: false, items: [] }));
  }

  const getRealDesktop2 = () => realDesktop2 || window.__comfyDesktop2 || null;
  const OVERRIDDEN_PROPS = new Set([
    "downloadModel",
    "startModelDownload",
    "cancelModelDownload",
    "getDownloadState",
    "listDownloads",
    "onDownloadProgress",
    "downloadTemplateInputAsset",
  ]);

  function resolveBridgeProp(prop) {
    if (prop === "downloadModel" || prop === "startModelDownload") {
      return podDownloadModel;
    }
    if (prop === "cancelModelDownload") {
      return podCancelDownload;
    }
    if (prop === "getDownloadState" || prop === "listDownloads") {
      return podGetDownloadState;
    }
    if (prop === "onDownloadProgress") {
      return (cb) => {
        if (typeof cb === "function") progressListeners.add(cb);
        return () => progressListeners.delete(cb);
      };
    }
    if (prop === "downloadTemplateInputAsset") {
      const src = getRealDesktop2();
      const realFn = src && src[prop];
      if (typeof realFn !== "function") {
        return async () => ({ ok: true });
      }
      return async (...args) => {
        const res = await realFn.apply(src, args);
        try {
          const first = args[0];
          const filename =
            typeof first === "string"
              ? first
              : String(first?.filename || first?.name || first?.targetPath || "");
          if (filename) {
            await fetch(`${BRIDGE_BASE}/sync_inputs`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ filenames: [filename] }),
            });
          }
        } catch {}
        return res;
      };
    }
    const src = getRealDesktop2();
    if (!src) return undefined;
    const value = src[prop];
    return typeof value === "function" ? value.bind(src) : value;
  }

  // Wrap an empty mutable object so ECMAScript Proxy invariants never fire on
  // Electron contextBridge objects whose properties are frozen non-configurable.
  const desktop2Bridge = new Proxy({}, {
    get(_target, prop) {
      return resolveBridgeProp(prop);
    },
    has(_target, prop) {
      if (OVERRIDDEN_PROPS.has(prop)) return true;
      const src = getRealDesktop2();
      return Boolean(src && prop in src);
    },
    ownKeys() {
      const keys = new Set(OVERRIDDEN_PROPS);
      const src = getRealDesktop2();
      if (src) {
        for (const k of Reflect.ownKeys(src)) keys.add(k);
      }
      return Array.from(keys);
    },
    getOwnPropertyDescriptor(_target, prop) {
      if (!OVERRIDDEN_PROPS.has(prop)) {
        const src = getRealDesktop2();
        if (!src || !(prop in src)) return undefined;
      }
      return {
        configurable: true,
        enumerable: true,
        writable: true,
        value: resolveBridgeProp(prop),
      };
    },
  });

  try {
    Object.defineProperty(window, "__rpDesktop2Bridge", {
      value: desktop2Bridge,
      configurable: true,
      writable: true,
    });
  } catch {
    window.__rpDesktop2Bridge = desktop2Bridge;
  }

  async function waitForComfyApp(timeoutMs) {
    const start = Date.now();
    while (Date.now() - start < timeoutMs) {
      const appObj = window.app || window.comfyAPI?.app?.app;
      if (appObj && typeof appObj.loadGraphData === "function") {
        return appObj;
      }
      await new Promise((r) => setTimeout(r, 150));
    }
    return null;
  }

  async function consumePendingLaunchIfAny() {
    try {
      const checkRes = await fetch(`${BRIDGE_BASE}/pending_launch`, { cache: "no-store" });
      if (!checkRes.ok) return;
      const checkData = await checkRes.json().catch(() => null);
      if (!checkData || !checkData.pending) return;

      const appObj = await waitForComfyApp(MAX_WAIT_APP_MS);
      if (!appObj) return;

      const consumeRes = await fetch(`${BRIDGE_BASE}/pending_launch/consume`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
      });
      if (!consumeRes.ok) return;
      const launch = await consumeRes.json().catch(() => null);
      if (!launch || !launch.pending) return;

      const kind = launch.kind || "graph";
      const payload = launch.payload;
      const name = launch.name || undefined;

      if (kind === "api" && typeof appObj.loadApiJson === "function") {
        await appObj.loadApiJson(payload, name);
      } else if (kind === "path" && typeof payload === "string") {
        if (appObj.workflows && typeof appObj.workflows.loadWorkflow === "function") {
          await appObj.workflows.loadWorkflow(payload);
        } else {
          const encoded = encodeURIComponent(
            payload.startsWith("workflows/") ? payload : `workflows/${payload.replace(/^\/+/, "")}`
          );
          const wfRes = await fetch(`/api/userdata/${encoded}`, { cache: "no-store" });
          if (wfRes.ok) {
            const graph = await wfRes.json();
            await appObj.loadGraphData(graph, true, true, name || payload);
          }
        }
      } else if (payload && typeof payload === "object") {
        await appObj.loadGraphData(payload, true, true, name);
      }
    } catch (err) {
      console.warn("[RunPod-Desktop] Failed applying pending workflow launch:", err);
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", consumePendingLaunchIfAny, { once: true });
  } else {
    consumePendingLaunchIfAny();
  }
})();
