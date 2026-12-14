/* Mango Leaf Diagnostics dashboard - vanilla JS, works offline. */
"use strict";

const $ = (sel) => document.querySelector(sel);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x, d = 1) => (x === null || x === undefined ? "n/a" : (x * 100).toFixed(d) + "%");
const fmtTime = (iso) => (iso ? iso.replace("T", " ") : "");

async function api(url, opts = {}) {
  let resp;
  try {
    resp = await fetch(url, opts);
  } catch (e) {
    return { ok: false, error: "Cannot reach the dashboard server. Is it still running?" };
  }
  let data;
  try { data = await resp.json(); } catch (e) { data = { ok: false, error: `Server returned ${resp.status}` }; }
  if (!resp.ok && data.ok === undefined) data.ok = false;
  return data;
}

async function refreshStatus() {
  const s = await api("/api/status");
  const el = $("#sysstatus");
  if (!el) return s;
  if (!s || s.errors === undefined) { el.textContent = "server unreachable"; el.className = "sysstatus bad"; return s; }
  const errs = Object.keys(s.errors || {});
  const parts = [];
  parts.push(s.camera && s.camera.running ? "camera OK" : "camera offline");
  parts.push(s.model ? "model OK" : "model missing");
  if (s.model && !s.model.threshold_calibrated)
    parts.push(s.model.threshold_source === "manual"
      ? `threshold ${Math.round(s.model.confidence_threshold * 100)}% (set manually, not calibrated)`
      : "threshold not calibrated");
  el.textContent = parts.join(" · ");
  el.className = "sysstatus " + (errs.length ? "warn" : "good");
  el.title = errs.length ? errs.map((k) => `${k}: ${s.errors[k]}`).join("\n") : `Model ${s.model?.version} (${s.model?.backend})`;
  return s;
}

/* ---------- result rendering (works for live results and stored scans) ---------- */
function normalize(r) {
  const d = r.details || {};
  const sev = r.severity && typeof r.severity === "object" ? r.severity : (d.severity || {
    available: r.severity_available, affected_area_percent: r.affected_area_percent, grade: r.severity, note: r.severity_note,
  });
  return {
    id: r.id, timestamp: r.timestamp, source: r.source,
    status: r.status, reason: r.uncertainty_reason,
    predicted_class: r.predicted_class, confidence: r.confidence,
    threshold: r.confidence_threshold ?? d.threshold,
    top_k: r.top_k || d.top_k || [],
    severity: sev || {},
    warnings: (r.quality && r.quality.warnings) || r.quality_warnings || [],
    timings: r.timings || d.timings || {},
    explanation: r.explanation || d.explanation || {},
    urls: r.urls || {},
    notification: r.notification,
    model_version: r.model_version,
    extra_warnings: r.warnings || [],
  };
}

function renderResult(raw, target) {
  const r = normalize(raw);
  const uncertain = r.status !== "diagnosis";
  const sev = r.severity;
  const healthy = (r.predicted_class || "").toLowerCase() === "healthy";
  let headline;
  if (uncertain) {
    headline = `<div class="verdict uncertain"><div class="big">UNCERTAIN</div>
      <div>Diagnosis uncertain. Please recapture the leaf under the imaging guide.</div>
      <div class="small">Reason: ${esc(r.reason)}. Most likely class: ${esc(r.predicted_class)} (${pct(r.confidence)}).</div></div>`;
  } else {
    headline = `<div class="verdict ${healthy ? "healthy" : "disease"}"><div class="big">${esc(r.predicted_class)}</div>
      <div>Confidence ${pct(r.confidence)} <span class="small muted">(threshold ${pct(r.threshold)})</span></div></div>`;
  }
  let sevHtml;
  if (sev.available) {
    const grade = sev.grade ? `<b>${esc(sev.grade)}</b> <span class="badge">prototype · not validated</span>` : `<span class="muted">not graded</span>`;
    sevHtml = `<div class="kv"><span>Estimated visible affected area</span><b>${Number(sev.affected_area_percent).toFixed(1)}%</b></div>
      <div class="kv"><span>Severity grade</span><span>${grade}</span></div>
      <div class="small muted">${esc(sev.note)}</div>`;
  } else {
    sevHtml = `<div class="kv"><span>Estimated visible affected area</span><span class="muted">unavailable</span></div>
      <div class="small muted">${esc(sev.note || "Severity unavailable.")}</div>`;
  }
  const warns = [...r.warnings.map((w) => w.message || w), ...r.extra_warnings];
  const warnHtml = warns.length ? `<ul class="warnings">${warns.map((w) => `<li>${esc(w)}</li>`).join("")}</ul>` : "";
  const topk = r.top_k.map(([c, p]) => `<div class="bar"><span>${esc(c)}</span><div class="track"><div style="width:${(p * 100).toFixed(1)}%"></div></div><span>${pct(p)}</span></div>`).join("");
  const imgs = [["original", "Original"], ["segmentation", "Leaf segmentation (green) & estimated affected area (magenta)"], ["explanation", "CNN explanation (Grad-CAM)"]]
    .filter(([k]) => r.urls[k])
    .map(([k, label]) => `<figure><a href="${r.urls[k]}" target="_blank"><img src="${r.urls[k]}?t=${Date.now()}" alt="${label}"></a><figcaption>${label}</figcaption></figure>`).join("");
  const expl = r.explanation && r.explanation.available
    ? `<div class="small muted">${esc(window.EXPLANATION_TEXT || r.explanation.text)} <br>Method: ${esc(r.explanation.method)}.${r.explanation.classified_region ? ` CNN input: ${esc(r.explanation.classified_region)}.` : ""}</div>` : "";
  const t = r.timings;
  const timing = `Inference ${t.inference_ms?.toFixed(0) ?? "?"} ms · total ${t.total_ms?.toFixed(0) ?? "?"} ms`;
  const notif = r.notification && r.notification.status !== "disabled"
    ? ` · notification: ${esc(r.notification.status)}${r.notification.reason ? " (" + esc(r.notification.reason) + ")" : ""}` : "";
  target.classList.remove("empty");
  target.innerHTML = `${headline}${warnHtml}
    <div class="section"><h3>Top classes</h3>${topk}</div>
    <div class="section"><h3>Visible affected area (image processing)</h3>${sevHtml}</div>
    <div class="figures">${imgs}</div>${expl}
    <div class="meta small muted">${esc(fmtTime(r.timestamp))} · ${timing}${notif}${r.id ? ` · <a href="/scan/${r.id}">scan #${r.id}</a>` : " · not saved"}
    ${r.model_version ? " · model " + esc(r.model_version) : ""}</div>`;
}

/* ---------- scan page ---------- */
function initScanPage() {
  const live = $("#live"), preview = $("#preview"), camMsg = $("#camera-msg"), stage = $("#stage-label");
  const bCap = $("#btn-capture"), bRe = $("#btn-retake"), bAn = $("#btn-analyze"), msg = $("#action-msg");
  const setMsg = (text, cls = "") => { msg.textContent = text; msg.className = "msg " + cls; };
  const showLive = () => { preview.hidden = true; live.hidden = false; stage.textContent = "LIVE"; live.src = "/video_feed?t=" + Date.now(); };

  live.addEventListener("error", async () => {
    const s = await api("/api/status");
    camMsg.hidden = false;
    camMsg.textContent = (s.camera && s.camera.error) || "Camera unavailable. Check USB connection or select another camera index.";
  });
  live.addEventListener("load", () => { camMsg.hidden = true; });

  bCap.onclick = async () => {
    bCap.disabled = true; setMsg("Capturing...");
    const r = await api("/api/capture", { method: "POST" });
    bCap.disabled = false;
    if (!r.ok) { setMsg(r.error, "bad"); return; }
    preview.src = "/api/capture/preview?t=" + Date.now();
    preview.hidden = false; live.hidden = true; stage.textContent = "CAPTURED";
    bRe.disabled = false; bAn.disabled = false; setMsg(r.message, "good");
  };
  bRe.onclick = async () => {
    await api("/api/retake", { method: "POST" });
    bRe.disabled = true; bAn.disabled = true; setMsg("Ready for a new capture."); showLive();
  };
  const runAnalysis = async (body) => {
    bAn.disabled = true; bCap.disabled = true; setMsg("Analyzing...");
    $("#result").innerHTML = '<div class="spinner"></div>';
    const r = await api("/api/analyze", { method: "POST", body });
    bCap.disabled = false;
    if (!r.ok) { setMsg(r.error, "bad"); $("#result").innerHTML = `<div class="verdict uncertain">${esc(r.error)}</div>`; return; }
    renderResult(r.result, $("#result"));
    setMsg("Analysis complete" + (r.result.id ? ` - saved as scan #${r.result.id}.` : "."), "good");
    bRe.disabled = true;
    if (!body) showLive();
  };
  bAn.onclick = () => runAnalysis(null);
  $("#upload-form").onsubmit = (e) => {
    e.preventDefault();
    const f = $("#upload").files[0];
    if (!f) { setMsg("Choose an image file first.", "bad"); return; }
    const fd = new FormData(); fd.append("image", f);
    runAnalysis(fd);
  };
  $("#btn-cam").onclick = async () => {
    const r = await api("/api/camera", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ index: $("#cam-index").value }) });
    setMsg(r.ok ? `Using ${r.camera}.` : r.error, r.ok ? "good" : "bad");
    showLive(); refreshStatus();
  };
  refreshStatus().then((s) => { if (s && s.camera && typeof s.camera.source === "string") { const m = s.camera.source.match(/index (\d+)/); if (m) $("#cam-index").value = m[1]; } });
  setInterval(refreshStatus, 10000);
}

/* ---------- history ---------- */
function initHistoryPage() {
  let offset = 0;
  const body = $("#hist tbody");
  async function load() {
    const r = await api(`/api/scans?limit=50&offset=${offset}`);
    if (!r.ok) { body.innerHTML = `<tr><td colspan="8" class="bad">${esc(r.error)}</td></tr>`; return; }
    if (offset === 0) body.innerHTML = "";
    $("#hist-count").textContent = `(${r.total})`;
    if (!r.scans.length && offset === 0) body.innerHTML = '<tr><td colspan="8" class="muted">No scans yet.</td></tr>';
    for (const s of r.scans) {
      const tr = document.createElement("tr");
      tr.className = s.status === "diagnosis" ? "" : "row-uncertain";
      tr.onclick = () => (location.href = `/scan/${s.id}`);
      tr.innerHTML = `<td>${s.id}</td><td>${esc(fmtTime(s.timestamp))}</td>
        <td>${s.status === "diagnosis" ? esc(s.predicted_class) : `<span class="badge warn">uncertain</span> <span class="muted">${esc(s.predicted_class)}</span>`}</td>
        <td>${pct(s.confidence)}</td><td>${s.affected_area_percent === null ? "n/a" : s.affected_area_percent.toFixed(1) + "%"}</td>
        <td>${esc(s.severity || "-")}</td><td>${s.inference_ms ? s.inference_ms.toFixed(0) + " ms" : ""}</td><td>${esc(s.source)}</td>`;
      body.appendChild(tr);
    }
    offset += r.scans.length;
    $("#more").hidden = offset >= r.total;
  }
  $("#more").onclick = load;
  load(); refreshStatus();
}

async function initScanDetail(id) {
  refreshStatus();
  const r = await api(`/api/scans/${id}`);
  if (!r.ok) { $("#result").textContent = r.error; return; }
  renderResult(r.scan, $("#result"));
}

/* ---------- summary ---------- */
async function initSummaryPage() {
  refreshStatus();
  const r = await api("/api/summary");
  if (!r.ok) { $("#stats").textContent = r.error; return; }
  const s = r.summary;
  const card = (label, value) => `<div class="stat"><div class="v">${value}</div><div class="l">${label}</div></div>`;
  $("#stats").innerHTML = card("total scans", s.total_scans) + card("confident diagnoses", s.diagnosed_scans) +
    card("uncertain", s.uncertain_scans) + card("average confidence", pct(s.average_confidence)) +
    card("avg. inference", s.average_inference_ms ? s.average_inference_ms.toFixed(0) + " ms" : "n/a");
  const bars = (obj) => {
    const total = Object.values(obj).reduce((a, b) => a + b, 0) || 1;
    const entries = Object.entries(obj);
    return entries.length ? entries.map(([k, v]) => `<div class="bar"><span>${esc(k)}</span><div class="track"><div style="width:${(100 * v / total).toFixed(1)}%"></div></div><span>${v}</span></div>`).join("") : '<div class="muted">No data yet.</div>';
  };
  $("#dist").innerHTML = bars(s.disease_distribution);
  $("#sev").innerHTML = bars(s.severity_distribution);
}
