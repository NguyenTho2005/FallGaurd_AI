"""Real-time skeleton / camera-preview viewer for the Streamlit dashboard.

Why this exists
---------------
The dashboard's freshness needs are ~1 Hz: events, counters and Telegram state do not
change faster than that, and re-running the whole page more often would burn CPU that the
pose model needs. A matplotlib skeleton redrawn on that timer therefore looks like a
slideshow, no matter how fast the pipeline is.

This component is rendered **once** and then polls the API from the browser at 10 Hz.
Two modes share the same iframe:

* ``skeleton`` (default, privacy mode) -- polls ``/pose/latest`` and draws 33 landmarks
  on a canvas. The browser never requests pixels.
* ``preview`` (opt-in) -- polls ``GET /camera/preview`` and displays a JPEG rendered by the
  backend from one RAM-only frame, with the skeleton already drawn on the exact frame.
  If the endpoint returns 403 (privacy mode) or keeps returning 404 (no frame captured),
  the component falls back to the skeleton-only canvas automatically.

If the browser cannot reach the API (backend stopped, or CORS narrowed to exclude the
dashboard) the viewer says so and keeps retrying; the rest of the page is unaffected.
"""

from __future__ import annotations

import json

import streamlit as st

_TEMPLATE = r"""
<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<style>
  html, body { margin: 0; padding: 0; background: #0f1117; }
  #wrap { position: relative; width: 100%; height: 100vh; background: #0f1117; }
  canvas { display: block; width: 100%; height: 100%; }
  #camera {
    position: absolute; inset: 0; width: 100%; height: 100%;
    object-fit: contain; background: #0f1117; display: none;
  }
  #wrap.preview #camera { display: block; }
  #wrap.preview canvas { display: none; }
  #hud {
    position: absolute; top: 10px; left: 12px; z-index: 2;
    font: 12px/1.6 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    color: #94a3b8; background: rgba(15, 17, 23, 0.72);
    padding: 5px 9px; border-radius: 7px; pointer-events: none;
  }
  #wrap.preview #hud { left: auto; right: 12px; }
  #dot {
    display: inline-block; width: 7px; height: 7px; border-radius: 50%;
    background: #f87171; margin-right: 6px; vertical-align: middle;
  }
  #dot.live { background: #34d399; }
  #msg {
    position: absolute; inset: 0; z-index: 1;
    display: flex; align-items: center; justify-content: center;
    color: #64748b; text-align: center; padding: 0 24px;
    font: 14px/1.6 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }
  #msg.hidden { display: none; }
</style>
</head>
<body>
<div id="wrap">
  <img id="camera" alt="Live camera with skeleton overlay (RAM-only, never saved)" />
  <canvas id="pose"></canvas>
  <div id="hud"><span id="dot"></span><span id="line">connecting…</span></div>
  <div id="msg">Waiting for the first pose…</div>
</div>
<script>
(() => {
  const API = __API__;
  const HZ = __HZ__;
  const MODE = __MODE__;
  const SOURCE = __SOURCE__;
  const KEY = __KEY__;
  const MIRROR = __MIRROR__;
  const OVERLAY = __OVERLAY__;
  const VIS = 0.3;

  const wrap = document.getElementById("wrap");
  const canvas = document.getElementById("pose");
  const ctx = canvas.getContext("2d");
  const img = document.getElementById("camera");
  const hud = document.getElementById("line");
  const dot = document.getElementById("dot");
  const msg = document.getElementById("msg");

  let mode = MODE === "preview" ? "preview" : "skeleton";
  let busy = false;
  let lastFrame = null;
  let lastOkAt = 0;
  let changed = 0;
  let rate = 0;
  let camera = "";
  let source = SOURCE || "";
  let seen = false;
  let objectUrl = null;
  let missingFrames = 0;

  if (mode === "preview") {
    wrap.classList.add("preview");
    msg.textContent = "Waiting for the first camera frame…";
    msg.classList.remove("hidden");
  }

  function headers() {
    return KEY ? { "X-API-Key": KEY } : {};
  }

  function resize() {
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.max(1, Math.round(rect.width * dpr));
    canvas.height = Math.max(1, Math.round(rect.height * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  window.addEventListener("resize", resize);

  let zoom = 0;       // smoothed auto-fit scale (0 = not initialised)
  let center = null;  // smoothed pose centre in canvas pixels

  function draw(data) {
    const rect = canvas.getBoundingClientRect();
    const W = rect.width;
    const H = rect.height;
    const padX = Math.max(18, W * 0.06);
    const padY = Math.max(18, H * 0.06);

    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#0f1117";
    ctx.fillRect(0, 0, W, H);

    if (!data) {
      zoom = 0;
      center = null;
      return;
    }

    const raw = data.landmarks.map((p) => [
      padX + Number(p[0]) * (W - 2 * padX),
      padY + Number(p[1]) * (H - 2 * padY),
      Number(p[3]),
    ]);
    const visible = (i) => raw[i] && raw[i][2] >= VIS && Number.isFinite(raw[i][0]);

    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    let joints = 0;
    for (let i = 0; i < raw.length; i += 1) {
      if (!visible(i)) continue;
      joints += 1;
      minX = Math.min(minX, raw[i][0]); maxX = Math.max(maxX, raw[i][0]);
      minY = Math.min(minY, raw[i][1]); maxY = Math.max(maxY, raw[i][1]);
    }
    if (!joints) return;

    // The CAUCAFall camera sits far enough back that a standing subject fills only a
    // fraction of the frame. Auto-fit keeps the skeleton legible on a projector without
    // inventing geometry: it scales and re-centres the same landmarks, and the HUD says
    // when zoom is active.
    const bw = Math.max(maxX - minX, 1);
    const bh = Math.max(maxY - minY, 1);
    const targetZoom = Math.max(1, Math.min(2.4, (0.62 * Math.min(W, H)) / Math.max(bw, bh)));
    const targetCx = (minX + maxX) / 2;
    const targetCy = (minY + maxY) / 2;

    if (!zoom) {
      zoom = targetZoom;
      center = [targetCx, targetCy];
    } else {
      zoom = zoom * 0.85 + targetZoom * 0.15;
      center = [center[0] * 0.85 + targetCx * 0.15, center[1] * 0.85 + targetCy * 0.15];
    }

    const pts = raw.map((p) => [
      (p[0] - center[0]) * zoom + W / 2,
      (p[1] - center[1]) * zoom + H / 2,
      p[2],
    ]);

    ctx.strokeStyle = "#34d399";
    ctx.lineWidth = Math.max(2, W / 240);
    ctx.lineCap = "round";
    ctx.beginPath();
    for (const [a, b] of data.connections) {
      if (visible(a) && visible(b)) {
        ctx.moveTo(pts[a][0], pts[a][1]);
        ctx.lineTo(pts[b][0], pts[b][1]);
      }
    }
    ctx.stroke();

    for (let i = 0; i < pts.length; i += 1) {
      if (!visible(i)) continue;
      ctx.beginPath();
      ctx.arc(pts[i][0], pts[i][1], i === 0 ? 6 : 3.2, 0, Math.PI * 2);
      ctx.fillStyle = i === 0 ? "#60a5fa" : "#a7f3d0";
      ctx.fill();
    }
  }

  function renderHud() {
    const parts = [];
    if (mode === "preview") {
      parts.push(source || camera || "camera");
      parts.push("RAM-only preview");
      if (rate > 0) parts.push("≈" + rate.toFixed(1) + " Hz");
    } else {
      if (camera) parts.push(camera);
      if (source) parts.push(source);
      if (lastFrame !== null) parts.push("frame " + lastFrame);
      if (rate > 0) parts.push("≈" + rate.toFixed(1) + " Hz");
      if (zoom > 1.05) parts.push("auto-fit " + zoom.toFixed(1) + "×");
    }
    hud.textContent = parts.length ? parts.join(" · ") : "waiting";
    dot.className = Date.now() - lastOkAt < 1500 ? "live" : "";
  }

  function useSkeleton(reason) {
    mode = "skeleton";
    wrap.classList.remove("preview");
    wrap.classList.add("fallback");
    if (reason) {
      msg.textContent = reason;
      msg.classList.remove("hidden");
    }
    lastFrame = null;
    zoom = 0;
    center = null;
  }

  async function tickPreview() {
    const query = "?overlay=" + (OVERLAY ? "true" : "false") +
                  "&mirror=" + (MIRROR ? "true" : "false");
    let response;
    try {
      response = await fetch(API + "/camera/preview" + query, {
        cache: "no-store",
        headers: headers(),
      });
    } catch (err) {
      msg.textContent = "Backend unreachable — is ./run.sh both still running?";
      msg.classList.remove("hidden");
      return;
    }

    if (response.ok) {
      missingFrames = 0;
      const blob = await response.blob();
      const next = URL.createObjectURL(blob);
      const previous = objectUrl;
      objectUrl = next;
      img.onload = () => {
        if (previous) URL.revokeObjectURL(previous);
      };
      img.src = next;
      lastOkAt = Date.now();
      seen = true;
      msg.classList.add("hidden");
      return;
    }

    if (response.status === 403) {
      useSkeleton("Camera preview is off (privacy mode) — showing the skeleton only.");
      return;
    }
    if (response.status === 404) {
      // The first frames can take a second to arrive; retry briefly before falling back.
      missingFrames += 1;
      if (missingFrames > 20) {
        useSkeleton("No camera frame yet — showing the skeleton only.");
      } else {
        msg.textContent = "Waiting for the first camera frame…";
        msg.classList.remove("hidden");
      }
      return;
    }
    if (response.status === 401) {
      msg.textContent = "Camera preview needs a valid FALLGUARD_API_KEY.";
      msg.classList.remove("hidden");
      return;
    }
    msg.textContent = "Camera preview error " + response.status + ".";
    msg.classList.remove("hidden");
  }

  async function tickSkeleton() {
    const response = await fetch(API + "/pose/latest", {
      cache: "no-store",
      headers: headers(),
    });
    if (response.status === 404) {
      seen = false;
      lastOkAt = Date.now();
      dot.className = "live";
      hud.textContent = "camera up · no pose yet";
      msg.textContent = "No pose detected yet — the monitor is running.";
      msg.classList.remove("hidden");
      draw(null);
    } else if (response.ok) {
      const data = await response.json();
      const frame = Number(data.frame_index);
      if (frame !== lastFrame) changed += 1;
      lastFrame = frame;
      camera = data.camera_id || "";
      source = data.source_label || source;
      lastOkAt = Date.now();
      seen = true;
      draw(data);
      msg.classList.add("hidden");
    }
  }

  async function tick() {
    if (busy) return;
    busy = true;
    try {
      if (mode === "preview") {
        await tickPreview();
      } else {
        await tickSkeleton();
      }
    } catch (err) {
      if (seen) {
        msg.textContent = "Backend unreachable — is ./run.sh both still running?";
        msg.classList.remove("hidden");
      }
    } finally {
      if (mode === "preview") changed += 1;
      renderHud();
      busy = false;
    }
  }

  setInterval(() => {
    rate = changed;
    changed = 0;
  }, 1000);
  setInterval(tick, Math.max(50, Math.round(1000 / HZ)));
  resize();
  tick();
})();
</script>
</body>
</html>
"""


def render_live_pose(
    api_url: str,
    *,
    height: int = 430,
    hz: int = 10,
    mode: str = "skeleton",
    source_label: str = "",
    api_key: str = "",
    mirror: bool = True,
    overlay: bool = True,
) -> None:
    """Render a self-contained, continuously updating skeleton or camera view.

    ``mode="skeleton"`` keeps the privacy-preserving default: landmarks only. The opt-in
    ``mode="preview"`` displays ``GET /camera/preview`` JPEGs (one RAM-only frame with the
    skeleton already aligned on it) and falls back to the skeleton canvas if the endpoint
    is disabled or never produces a frame.

    ``height`` is in CSS pixels and should leave room for the surrounding panels.
    """
    if mode not in {"skeleton", "preview"}:
        raise ValueError(f"unknown live view mode: {mode!r}")
    base = api_url.rstrip("/")
    html = (
        _TEMPLATE.replace("__API__", json.dumps(base))
        .replace("__HZ__", str(int(hz)))
        .replace("__MODE__", json.dumps(mode))
        .replace("__SOURCE__", json.dumps(source_label or ""))
        .replace("__KEY__", json.dumps(api_key or ""))
        .replace("__MIRROR__", "true" if mirror else "false")
        .replace("__OVERLAY__", "true" if overlay else "false")
    )
    st.iframe(html, height=height)
