"""Real-time skeleton viewer for the Streamlit dashboard.

Why this exists
---------------
The dashboard's freshness needs are ~1 Hz: events, counters and Telegram state do not
change faster than that, and re-running the whole page more often would burn CPU that the
pose model needs. A matplotlib skeleton redrawn on that timer therefore looks like a
slideshow, no matter how fast the pipeline is.

This component is rendered **once** and then polls ``/pose/latest`` from the browser at
10 Hz, drawing on a canvas. It never requests pixels: the endpoint only exposes 33
landmarks, which is the dashboard's privacy-preserving visualisation.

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
  #hud {
    position: absolute; top: 10px; left: 12px; z-index: 2;
    font: 12px/1.6 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    color: #94a3b8; background: rgba(15, 17, 23, 0.72);
    padding: 5px 9px; border-radius: 7px; pointer-events: none;
  }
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
  <canvas id="pose"></canvas>
  <div id="hud"><span id="dot"></span><span id="line">connecting…</span></div>
  <div id="msg">Waiting for the first pose…</div>
</div>
<script>
(() => {
  const API = __API__;
  const HZ = __HZ__;
  const VIS = 0.3;

  const canvas = document.getElementById("pose");
  const ctx = canvas.getContext("2d");
  const hud = document.getElementById("line");
  const dot = document.getElementById("dot");
  const msg = document.getElementById("msg");

  let busy = false;
  let lastFrame = null;
  let lastOkAt = 0;
  let changed = 0;
  let rate = 0;
  let camera = "";
  let source = "";
  let seen = false;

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
    if (camera) parts.push(camera);
    if (source) parts.push(source);
    if (lastFrame !== null) parts.push("frame " + lastFrame);
    if (rate > 0) parts.push("≈" + rate.toFixed(1) + " Hz");
    if (zoom > 1.05) parts.push("auto-fit " + zoom.toFixed(1) + "×");
    hud.textContent = parts.length ? parts.join(" · ") : "waiting";
    dot.className = Date.now() - lastOkAt < 1500 ? "live" : "";
  }

  async function tick() {
    if (busy) return;
    busy = true;
    try {
      const response = await fetch(API + "/pose/latest", { cache: "no-store" });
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
        source = data.source_label || "";
        lastOkAt = Date.now();
        seen = true;
        draw(data);
        msg.classList.add("hidden");
      }
    } catch (err) {
      if (seen) {
        msg.textContent = "Backend unreachable — is ./run.sh demo-backup still running?";
        msg.classList.remove("hidden");
      }
    } finally {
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


def render_live_pose(api_url: str, *, height: int = 430, hz: int = 10) -> None:
    """Render a self-contained, continuously updating skeleton view.

    ``height`` is in CSS pixels and should leave room for the surrounding panels.
    """
    base = api_url.rstrip("/")
    html = _TEMPLATE.replace("__API__", json.dumps(base)).replace("__HZ__", str(int(hz)))
    st.iframe(html, height=height)
