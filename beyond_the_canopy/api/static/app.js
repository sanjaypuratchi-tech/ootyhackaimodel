let currentOffline = false;

function escapeHtml(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

async function api(path, options = {}) {
  const res = await fetch(path, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
  return data;
}

function setModeUI(offline) {
  currentOffline = offline;
  const pill = document.getElementById("mode-pill");
  const btn = document.getElementById("toggle-offline-btn");
  if (offline) {
    pill.textContent = "OFFLINE";
    pill.className = "pill warn";
    btn.textContent = "Go Online";
  } else {
    pill.textContent = "ONLINE";
    pill.className = "pill ok";
    btn.textContent = "Go Offline";
  }
}

/* Tab switching */
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
    btn.classList.add("active");
    const target = btn.dataset.view;
    document.getElementById(`view-${target}`).classList.add("active");
    loadTabData(target);
  });
});

document.getElementById("toggle-offline-btn").addEventListener("click", async () => {
  const res = await api("/api/system/connectivity", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ offline_mode: !currentOffline }),
  });
  setModeUI(res.offline_mode);
});

/* Browser GPS — "Use My Location" */
function useMyLocation() {
  const pill = document.getElementById("location-pill");
  if (!navigator.geolocation) {
    pill.textContent = "Location: Nilgiris (11.41, 76.70)";
    document.getElementById("user-lat").value = 11.4102;
    document.getElementById("user-lon").value = 76.6950;
    return;
  }
  pill.textContent = "Locating...";
  navigator.geolocation.getCurrentPosition(
    (pos) => {
      const lat = pos.coords.latitude.toFixed(4);
      const lon = pos.coords.longitude.toFixed(4);
      document.getElementById("user-lat").value = lat;
      document.getElementById("user-lon").value = lon;
      pill.textContent = `Location: ${lat}, ${lon}`;
      pill.className = "pill ok";
    },
    () => {
      // Fallback to Ooty / Nilgiris default if browser denies GPS
      document.getElementById("user-lat").value = 11.4102;
      document.getElementById("user-lon").value = 76.6950;
      pill.textContent = "Location: Ooty/Nilgiris (11.41, 76.70)";
      pill.className = "pill warn";
    },
    { timeout: 6000 }
  );
}

let liveCamStream = null;
let mediaRecorder = null;
let micChunks = [];
let lastObservationId = null;

async function startLiveCamera() {
  const status = document.getElementById("capture-status");
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    status.textContent = "Camera API unavailable here — please use file upload below.";
    return;
  }
  try {
    liveCamStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
    const vid = document.getElementById("live-video");
    vid.srcObject = liveCamStream;
    document.getElementById("live-camera-box").style.display = "block";
    status.textContent = "Camera ready (explicit permission granted).";
  } catch (err) {
    status.textContent = "Camera permission denied — file upload remains fully available.";
  }
}

function stopLiveCamera() {
  if (liveCamStream) {
    liveCamStream.getTracks().forEach((t) => t.stop());
    liveCamStream = null;
  }
  document.getElementById("live-camera-box").style.display = "none";
}

function snapCameraPhoto() {
  const vid = document.getElementById("live-video");
  const c = document.createElement("canvas");
  c.width = vid.videoWidth || 640;
  c.height = vid.videoHeight || 480;
  c.getContext("2d").drawImage(vid, 0, 0);
  c.toBlob(async (blob) => {
    stopLiveCamera();
    if (!blob) return;
    const file = new File([blob], `live_camera_${Date.now()}.jpg`, { type: "image/jpeg" });
    await runFileIdentification(file, "image");
  }, "image/jpeg", 0.92);
}

function _encodeWavBlob(audioBuffer) {
  const numCh = 1;
  const sr = audioBuffer.sampleRate || 32000;
  const chData = audioBuffer.getChannelData(0);
  const bytesPerSample = 2;
  const dataLen = chData.length * bytesPerSample;
  const buf = new ArrayBuffer(44 + dataLen);
  const view = new DataView(buf);
  const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + dataLen, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, numCh, true);
  view.setUint32(24, sr, true);
  view.setUint32(28, sr * numCh * bytesPerSample, true);
  view.setUint16(32, numCh * bytesPerSample, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, dataLen, true);
  let offset = 44;
  for (let i = 0; i < chData.length; i++) {
    const s = Math.max(-1, Math.min(1, chData[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buf], { type: "audio/wav" });
}

async function toggleLiveMic() {
  const btn = document.getElementById("mic-record-btn");
  const status = document.getElementById("capture-status");
  if (mediaRecorder && mediaRecorder.state === "recording") {
    mediaRecorder.stop();
    btn.textContent = "Record Live Audio";
    return;
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    status.textContent = "Microphone API unavailable — please upload a WAV/MP3/FLAC file.";
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    micChunks = [];
    mediaRecorder = new MediaRecorder(stream);
    mediaRecorder.ondataavailable = (e) => { if (e.data.size > 0) micChunks.push(e.data); };
    mediaRecorder.onstop = async () => {
      stream.getTracks().forEach((t) => t.stop());
      const rawBlob = new Blob(micChunks, { type: mediaRecorder.mimeType || "audio/webm" });
      status.textContent = "Encoding 16-bit WAV clip (single-mic) and analysing...";
      try {
        const ctx = new (window.AudioContext || window.webkitAudioContext)();
        const decoded = await ctx.decodeAudioData(await rawBlob.arrayBuffer());
        const wavBlob = _encodeWavBlob(decoded);
        await ctx.close();
        const file = new File([wavBlob], `live_mic_${Date.now()}.wav`, { type: "audio/wav" });
        await runFileIdentification(file, "audio");
      } catch (_encErr) {
        const file = new File([rawBlob], `live_mic_${Date.now()}.wav`, { type: "audio/wav" });
        await runFileIdentification(file, "audio");
      }
    };
    mediaRecorder.start();
    btn.textContent = "Stop Recording";
    status.textContent = "Recording from microphone...";
  } catch (err) {
    status.textContent = "Microphone permission denied — audio file upload remains fully available.";
  }
}

async function loadTabData(tab) {
  try {
    if (tab === "identify") await loadDashboard();
    if (tab === "ghost") await loadGhostPopulation();
    if (tab === "habitat") await loadEcologyMap();
    if (tab === "unknown") await loadResearchCases();
    if (tab === "sensors") await loadSensors();
    if (tab === "evaluator") await loadEvaluatorReport();
    if (tab === "system") await loadSystem();
  } catch (err) {
    console.error(err);
  }
}

/* Unified Identify Upload (Photo, Audio, Thermal, or Multi-Animal Video) */
async function identifyUpload() {
  const fileInput = document.getElementById("unified-file");
  if (!fileInput.files.length) {
    alert("Please select a photo, audio recording, video, or thermal image first.");
    return;
  }
  await runFileIdentification(fileInput.files[0], document.getElementById("unified-type").value);
}

async function runFileIdentification(file, typeVal) {
  const outWrap = document.getElementById("identify-output");
  const summaryEl = document.getElementById("human-summary");
  const bioEl = document.getElementById("biogeography-panel");
  const deepEl = document.getElementById("deep-analysis-panel");
  const rawEl = document.getElementById("identify-raw");
  const forensicOut = document.getElementById("forensic-output");
  if (forensicOut) forensicOut.style.display = "none";
  if (deepEl) deepEl.innerHTML = "";

  const isVideo = typeVal === "video" || /\.(mp4|mov|avi)$/i.test(file.name);
  const fd = new FormData();
  fd.append("file", file);
  const lat = document.getElementById("user-lat").value;
  const lon = document.getElementById("user-lon").value;
  const hab = document.getElementById("user-habitat").value.trim();
  if (lat) fd.append("latitude", lat);
  if (lon) fd.append("longitude", lon);
  if (hab) fd.append("habitat", hab);

  outWrap.style.display = "block";
  summaryEl.innerHTML = `<p class="muted mono">Running multi-stage local inference on your device...</p>`;
  bioEl.innerHTML = "";

  try {
    if (isVideo) {
      fd.append("mode", "efficient");
      const res = await api("/api/observations/video", { method: "POST", body: fd });
      lastObservationId = res.observation_id;
      rawEl.textContent = JSON.stringify(res, null, 2);
      summaryEl.innerHTML = `
        <div class="row" style="margin-top:0;"><span class="pill ok">VIDEO TRACKED</span><span class="pill">${res.frames_examined_count} frames examined</span></div>
        <div class="species-name">${res.animal_tracks_detected} Animal Track(s) Detected</div>
        ${(res.tracks || []).map((t) => `<div class="bio-box native" style="margin-top:8px;">
          <strong>${t.track_id}: ${t.species_decision}</strong> (${Math.round((t.confidence_score || 0) * 100)}%)
          <div class="muted">Seen ${t.first_timestamp_sec}s – ${t.last_timestamp_sec}s across ${t.frames_tracked} frames · Behaviour: ${(t.behaviour_timeline?.[0]?.behaviour || "observed")}</div>
        </div>`).join("") || `<p class="muted">No moving animals detected in sampled frames.</p>`}
      `;
      renderFeedbackBar(res.observation_id);
      loadDashboard();
      return;
    }

    if (typeVal === "nir") {
      fd.append("modality", "image");
      fd.append("spectrum_type", "nir");
    } else if (typeVal !== "auto") {
      fd.append("modality", typeVal);
    }

    const res = await api("/api/observations/upload", { method: "POST", body: fd });
    lastObservationId = res.observation_id;
    rawEl.textContent = JSON.stringify(res, null, 2);
    renderHumanResult(file, res);
    renderFeedbackBar(res.observation_id);
    renderForensicButtons(res);
    if (res.modality === "audio") {
      loadAudioDeepPanel(res.observation_id, res);
    } else if (res.modality === "image") {
      renderImageDeepLauncher(res.observation_id);
    }
    loadDashboard();
  } catch (err) {
    summaryEl.innerHTML = `<p style="color:var(--coral);">Could not analyze file: ${err.message}</p>`;
  }
}

function renderFeedbackBar(obsId) {
  const bar = document.getElementById("feedback-bar");
  if (!bar) return;
  bar.innerHTML = `
    <span class="muted mono" style="margin:0;font-size:0.74rem;">Human Review:</span>
    <button class="btn secondary" onclick="sendFeedback('${obsId}','confirm')">Confirm Match</button>
    <button class="btn secondary" onclick="sendFeedback('${obsId}','mark_unknown')">Mark Unknown</button>
    <input type="text" id="fb-correction" placeholder="Correct species name..." style="width:180px;padding:6px 9px;" />
    <button class="btn secondary" onclick="sendFeedback('${obsId}','correct_species')">Submit Correction</button>
    <span id="fb-status" class="muted mono" style="margin:0;font-size:0.74rem;"></span>
  `;
}

async function sendFeedback(obsId, action) {
  const corr = document.getElementById("fb-correction")?.value.trim() || null;
  const res = await api("/api/system/feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      observation_id: obsId,
      action,
      corrected_species: action === "correct_species" ? corr : null,
      reason: "Reviewer action from Beyond the Canopy UI",
    }),
  });
  document.getElementById("fb-status").textContent = `Saved (${res.action}) — deployed model unchanged until validated.`;
}

function renderForensicButtons(res) {
  const wrap = document.getElementById("forensic-actions");
  if (!wrap) return;
  const id = res.observation_id;
  if (res.modality === "audio") {
    wrap.innerHTML = `
      <button class="btn secondary" onclick="loadForensic('/api/observations/${id}/audio-atomic')">Raw 20-Band Atomic Audio JSON</button>
      <button class="btn secondary" onclick="loadForensic('/api/observations/${id}/spatial-audio')">Raw Spatial TDOA JSON</button>
    `;
  } else if (res.modality === "image") {
    wrap.innerHTML = `<button class="btn secondary" onclick="loadForensic('/api/observations/${id}/visual-forensics')">Raw 25 Visual Forensic Maps JSON</button>`;
  } else {
    wrap.innerHTML = "";
  }
}

async function loadForensic(url) {
  const el = document.getElementById("forensic-output");
  el.style.display = "block";
  el.textContent = "Computing forensic breakdown...";
  const data = await api(url);
  el.textContent = JSON.stringify(data, null, 2);
}

function playAudioFragment(obsId, startSec, endSec, denoised, eventId) {
  const player = document.getElementById("fragment-audio-player");
  const status = document.getElementById("fragment-player-label");
  if (!player) return;
  const url = `/api/observations/${obsId}/audio-segment?start=${startSec}&end=${endSec}&denoised=${denoised ? "true" : "false"}&t=${Date.now()}`;
  player.src = url;
  player.load();
  player.play().catch(() => {});
  if (status) {
    status.textContent = `Playing ${eventId} (${startSec}s – ${endSec}s) · ${denoised ? "Noise-Reduced" : "Original Unmodified"}`;
  }
}

async function loadAudioDeepPanel(obsId, res) {
  const panel = document.getElementById("deep-analysis-panel");
  if (!panel) return;
  panel.innerHTML = `<div class="deep-panel"><p class="muted mono" style="margin:0;">Running 20-band spectral decomposition, denoising &amp; biological event segmentation...</p></div>`;
  try {
    const [atomic, spatial] = await Promise.all([
      api(`/api/observations/${obsId}/audio-atomic`),
      api(`/api/observations/${obsId}/spatial-audio`).catch(() => null),
    ]);
    const insp = atomic.inspection || {};
    const bands = atomic.frequency_bands || [];
    const events = atomic.biological_events || [];
    const denoise = atomic.denoising || {};
    const feat = res.features || {};

    const maxEnergy = Math.max(1e-9, ...bands.map((b) => Number(b.spectral_energy || 0)));
    const bandBarsHtml = bands.map((b) => {
      const logNorm = Math.log1p(Number(b.spectral_energy || 0) / maxEnergy * 50) / Math.log1p(50);
      const pct = Math.max(6, Math.round(logNorm * 100));
      const tierCls = b.tier === "low_frequency" || b.tier === "lower_mid" ? "tier-low" : (b.tier === "mid_frequency" || b.tier === "upper_mid" ? "tier-mid" : "tier-high");
      const hzLabel = b.freq_high_hz >= 1000 ? `${(b.freq_high_hz / 1000).toFixed(1)}k` : `${Math.round(b.freq_high_hz)}`;
      return `<div class="band-col" title="Band ${b.band_index} (${b.tier}): ${b.freq_low_hz}–${b.freq_high_hz} Hz | Peak: ${b.peak_frequency_hz} Hz | SNR: ${b.snr_db} dB | Harmonicity: ${b.harmonic_structure_ratio}">
        <div class="band-bar ${tierCls}" style="height:${pct}%"></div>
        <span class="band-lbl">${hzLabel}</span>
      </div>`;
    }).join("");

    const firstEv = events[0];
    const defaultSrc = firstEv
      ? `/api/observations/${obsId}/audio-segment?start=${firstEv.start_sec}&end=${firstEv.end_sec}&denoised=false`
      : `/api/observations/${obsId}/audio-segment?start=0&end=${Math.min(3, insp.duration_sec || 2)}&denoised=false`;

    const eventsRows = events.length
      ? events.map((ev) => {
          const badge = ev.classification_status === "candidate_biological_event"
            ? `<span class="pill ok">Biological Signal</span>`
            : ev.classification_status === "environmental_interference"
            ? `<span class="pill">Env Noise</span>`
            : `<span class="pill warn">Uncertain</span>`;
          return `<tr>
            <td class="mono">${ev.event_id}</td>
            <td class="mono">${ev.start_sec}s – ${ev.end_sec}s</td>
            <td class="mono">${ev.dominant_freq_hz} Hz</td>
            <td class="mono">${ev.snr_db} dB</td>
            <td class="mono">${Math.round((ev.event_confidence || 0) * 100)}%</td>
            <td>${badge}</td>
            <td>
              <button class="btn secondary sm" onclick="playAudioFragment('${obsId}', ${ev.start_sec}, ${ev.end_sec}, false, '${ev.event_id}')">Original</button>
              <button class="btn secondary sm" onclick="playAudioFragment('${obsId}', ${ev.start_sec}, ${ev.end_sec}, true, '${ev.event_id}')">Denoised</button>
            </td>
          </tr>`;
        }).join("")
      : `<tr><td colspan="7" class="muted">No distinct biological fragments exceeded threshold.</td></tr>`;

    panel.innerHTML = `
      <div class="deep-panel">
        <div class="row" style="margin-top:0;justify-content:space-between;">
          <h4 style="margin:0;">Deep Acoustic Analysis &amp; Sound Fragment Player</h4>
          <span class="pill ok">${bands.length} Frequency Bands · ${events.length} Fragments</span>
        </div>

        <div class="stats-row" style="margin:10px 0 12px;">
          <div class="stat-box"><div class="stat-label">Peak Fundamental</div><div class="stat-val" style="font-size:1.05rem;">${feat.peak_frequency_hz ?? "—"} Hz</div></div>
          <div class="stat-box"><div class="stat-label">Spectral Centroid</div><div class="stat-val" style="font-size:1.05rem;">${feat.spectral_centroid_hz ?? "—"} Hz</div></div>
          <div class="stat-box"><div class="stat-label">SNR Estimate</div><div class="stat-val" style="font-size:1.05rem;">${feat.snr_estimate_db ?? "—"} dB</div></div>
          <div class="stat-box"><div class="stat-label">MAAD Complexity (ACI)</div><div class="stat-val" style="font-size:1.05rem;">${feat.maad_aci ?? "—"}</div></div>
          <div class="stat-box"><div class="stat-label">Sample Rate / Ch</div><div class="stat-val" style="font-size:1.05rem;">${insp.sample_rate_hz ? (insp.sample_rate_hz / 1000).toFixed(1) + "k" : "—"} · ${insp.channels || 1}ch</div></div>
        </div>

        <div class="muted mono" style="font-size:0.72rem;margin-bottom:4px;">
          ${bands.length}-Band Spectral Energy Distribution (Hz ceiling per band · hover bars for exact SNR &amp; harmonicity)
        </div>
        <div class="band-chart">${bandBarsHtml}</div>

        <div class="fragment-player-box">
          <div style="min-width:210px;">
            <strong class="mono" style="font-size:0.74rem;color:var(--green);display:block;">FRAGMENT AUDIO PLAYER</strong>
            <span id="fragment-player-label" class="muted mono" style="font-size:0.72rem;margin:0;">${firstEv ? `Ready: ${firstEv.event_id} (${firstEv.start_sec}s – ${firstEv.end_sec}s) · Original` : "Ready to play segment"}</span>
          </div>
          <audio id="fragment-audio-player" controls src="${defaultSrc}"></audio>
        </div>

        <div style="overflow-x:auto;">
          <table>
            <thead>
              <tr><th>Fragment</th><th>Time Window</th><th>Dominant Freq</th><th>SNR</th><th>Conf</th><th>Status</th><th>Listen</th></tr>
            </thead>
            <tbody>${eventsRows}</tbody>
          </table>
        </div>

        <div class="muted mono" style="font-size:0.72rem;margin-top:10px;margin-bottom:0;">
          Denoising: ${denoise.method || "spectral_subtraction"} (original preserved: ${atomic.original_preserved ? "YES" : "NO"}, distortion risk: ${denoise.potentially_destructive ? "flagged" : "low"}) ·
          Spatial TDOA: ${spatial ? (spatial.spatial_localisation_available ? `Active (${spatial.estimated_sound_direction_deg}°)` : `Disabled (${spatial.reason})`) : "Not checked"}
        </div>
      </div>
    `;
  } catch (err) {
    panel.innerHTML = `<div class="deep-panel"><p style="color:var(--coral);margin:0;">Deep audio analysis failed: ${err.message}</p></div>`;
  }
}

function renderImageDeepLauncher(obsId) {
  const panel = document.getElementById("deep-analysis-panel");
  if (!panel) return;
  panel.innerHTML = `
    <div class="deep-panel" style="padding:12px 16px;">
      <div class="row" style="margin:0;justify-content:space-between;">
        <div>
          <strong class="mono" style="font-size:0.78rem;color:var(--green);">DEEP VISUAL &amp; ANATOMICAL FORENSICS</strong>
          <div class="muted" style="margin:2px 0 0;font-size:0.82rem;">Inspect 25 colour/texture/edge representations, anatomical patch clarity, and skull/condition guardrails.</div>
        </div>
        <button class="btn secondary" onclick="loadImageDeepPanel('${obsId}')">Run 25-Map Visual Forensics</button>
      </div>
    </div>
  `;
}

async function loadImageDeepPanel(obsId) {
  const panel = document.getElementById("deep-analysis-panel");
  if (!panel) return;
  panel.innerHTML = `<div class="deep-panel"><p class="muted mono" style="margin:0;">Computing 25 visual representations, coat markings &amp; anatomical patch diagnostics...</p></div>`;
  try {
    const data = await api(`/api/observations/${encodeURIComponent(obsId)}/visual-forensics`);
    const dims = data.source_dimensions || {};
    const color = data.color_representations || {};
    const freq = data.frequency_and_texture_representations || {};
    const shape = data.shape_and_patch_representations || {};
    const patches = shape.anatomical_patches || [];
    const coat = data.coat_and_marking_signature || {};
    const anat = data.anatomical_and_condition_module || {};
    const extProps = anat.external_proportions || {};
    const cond = anat.body_condition_and_health || {};

    panel.innerHTML = `
      <div class="deep-panel">
        <div class="row" style="margin-top:0;justify-content:space-between;">
          <h4 style="margin:0;">Visual &amp; Morphology Forensics (${escapeHtml(data.representations_generated || 25)} Maps)</h4>
          <span class="pill ok">${escapeHtml(dims.width || "?")}×${escapeHtml(dims.height || "?")}px · ${escapeHtml((coat.pattern_classification || "analyzed").replace(/_/g, " "))}</span>
        </div>
        <div class="stats-row" style="margin:10px 0 12px;">
          <div class="stat-box"><div class="stat-label">Sharpness</div><div class="stat-val" style="font-size:1.05rem;">${escapeHtml(freq.laplacian_sharpness_var ?? "—")}</div></div>
          <div class="stat-box"><div class="stat-label">Exposure</div><div class="stat-val" style="font-size:1.05rem;">${escapeHtml(color.value_exposure_mean ?? "—")}</div></div>
          <div class="stat-box"><div class="stat-label">Contrast</div><div class="stat-val" style="font-size:1.05rem;">${escapeHtml(color.grayscale_contrast_std ?? "—")}</div></div>
          <div class="stat-box"><div class="stat-label">Re-ID Marks</div><div class="stat-val" style="font-size:1.05rem;">${escapeHtml(coat.marking_count ?? 0)}</div></div>
        </div>
        <div style="margin-bottom:10px;">
          <strong class="mono" style="font-size:0.72rem;color:var(--muted);">ANATOMICAL PATCH CLARITY &amp; MORPHOLOGY</strong>
          <table>
            <thead><tr><th>Region</th><th>Sharpness</th><th>Edge Density</th><th>Status</th></tr></thead>
            <tbody>${patches.slice(0, 8).map((pt) => `<tr>
              <td class="mono">${escapeHtml((pt.region_name || "").replace(/_/g, " "))}</td>
              <td class="mono">${escapeHtml(pt.local_sharpness ?? "—")}</td>
              <td class="mono">${escapeHtml(pt.edge_density ?? "—")}</td>
              <td><span class="pill ${pt.quality_status === "clear" ? "ok" : "warn"}">${pt.quality_status === "clear" ? "Clear Evidence" : "Low Clarity"}</span></td>
            </tr>`).join("")}</tbody>
          </table>
        </div>
        <div class="muted" style="font-size:0.82rem;margin:0;line-height:1.5;">
          <strong>Body Profile:</strong> ${escapeHtml((extProps.body_silhouette_type || "n/a").replace(/_/g, " "))} (aspect ratio ${escapeHtml(extProps.subject_aspect_ratio ?? "—")}) ·
          <strong>Coat Pattern:</strong> ${escapeHtml((coat.pattern_classification || "n/a").replace(/_/g, " "))} ·
          <strong>Osteology / Skull:</strong> ${escapeHtml(anat.skull_comparison_note || "")}<br/>
          <strong>Clinical Guardrail:</strong> ${escapeHtml(cond.clinical_disclaimer || "Exterior photograph — internal health/injury not fabricated.")}
        </div>
      </div>
    `;
  } catch (err) {
    panel.innerHTML = `<div class="deep-panel"><p style="color:var(--coral);margin:0;">Visual forensics failed: ${escapeHtml(err.message)}</p></div>`;
  }
}

async function loadGhostPopulation() {
  const kpi = document.getElementById("ghost-kpi-row");
  const fw = document.getElementById("ghost-firmware-box");
  const regEl = document.getElementById("ghost-regional-table");
  const planEl = document.getElementById("ghost-plan-table");
  try {
    const data = await api("/api/ghost/summary");
    const cv = data.cal_validation_report.dynamic_occupancy_hmm_metrics;
    const naive = data.cal_validation_report.naive_raw_detection_baseline;
    const fwCal = data.cal_validation_report.firmware_calibration;
    const plan = data.field_verification_plan;

    kpi.innerHTML = [
      ["HMM Occupancy AUROC", cv.auroc],
      ["Naive Baseline AUROC", naive.auroc],
      ["HMM Brier Score", cv.brier_score],
      ["Calibration ECE", cv.calibration_ece],
      ["BLIND Leakage", "0 sites"],
    ].map(([l, v]) => `<div class="stat-box"><div class="stat-label">${l}</div><div class="stat-val">${v}</div></div>`).join("");

    fw.innerHTML = `<div class="bio-box migratory">
      <strong>Firmware Calibration Discovery (F1 → F2)</strong>
      <p class="muted" style="margin:4px 0 0;">On CAL sites, Firmware F2 more than doubled false-positive detections (<strong>${(fwCal.cal_false_positive_rate_f1 * 100).toFixed(1)}% → ${(fwCal.cal_false_positive_rate_f2 * 100).toFixed(1)}%</strong>) and inflated absent-site model scores (${fwCal.score_mean_by_state_firmware.occ0_F1.mean} → ${fwCal.score_mean_by_state_firmware.occ0_F2.mean}). Our dual-state HMM corrects this bias explicitly.</p>
    </div>`;

    const regs = data.sampling_bias_report.regional_summary || [];
    const diverged = regs.find((r) => r.naive_delta > 0 && r.occ_delta < 0);
    const noteEl = document.getElementById("ghost-regional-note");
    if (noteEl) {
      noteEl.textContent = diverged
        ? `Live model finding: ${diverged.region} shows an apparent raw detection increase (${diverged.naive_delta > 0 ? "+" : ""}${diverged.naive_delta}) driven by sampling/firmware bias while true estimated occupancy declined (${diverged.occ_delta}).`
        : "Live comparison of raw detection changes versus bias-corrected HMM occupancy across all regions.";
    }
    regEl.innerHTML = `<table>
      <thead><tr><th>Region</th><th>Naive Det Δ (W0→W3)</th><th>Adjusted Occ Δ (W0→W3)</th><th>Local Loss Candidates</th><th>Mean Uncertainty (H)</th></tr></thead>
      <tbody>${regs.map((r) => `<tr>
        <td class="mono"><strong>${r.region}</strong></td>
        <td class="mono">${r.naive_delta > 0 ? "+" : ""}${r.naive_delta}</td>
        <td class="mono" style="color:${r.occ_delta < -0.02 ? "var(--coral)" : "var(--green)"}">${r.occ_delta > 0 ? "+" : ""}${r.occ_delta}</td>
        <td class="mono">${r.local_extinction_candidates}</td>
        <td class="mono">${r.mean_entropy}</td>
      </tr>`).join("")}</tbody>
    </table>`;

    document.getElementById("ghost-budget-pill").textContent = `Budget: ${plan.total_resource_allocated} / ${plan.budget_limit} (${plan.total_sites_selected} sites · N:${plan.selected_count_by_region.NORTH} C:${plan.selected_count_by_region.CENTRAL} S:${plan.selected_count_by_region.SOUTH})`;
    planEl.innerHTML = `<table>
      <thead><tr><th>Site</th><th>Region</th><th>Split</th><th>Cost</th><th>Priority Species</th><th>Rationale</th></tr></thead>
      <tbody>${(plan.selected_sites || []).map((s) => `<tr>
        <td class="mono">${s.site_id}</td>
        <td class="mono">${s.region}</td>
        <td><span class="pill ${s.split === "BLIND" ? "warn" : "ok"}">${s.split}</span></td>
        <td class="mono">${s.audit_cost}</td>
        <td class="mono">${(s.priority_species || []).join(", ")}</td>
        <td class="muted" style="margin:0;">${s.selection_reason}</td>
      </tr>`).join("")}</tbody>
    </table>`;
  } catch (err) {
    const noteEl = document.getElementById("ghost-regional-note");
    if (noteEl) noteEl.textContent = "Click 'Run Pipeline Now' above to generate live HMM occupancy & MILP verification reports.";
    const budgetEl = document.getElementById("ghost-budget-pill");
    if (budgetEl) budgetEl.textContent = "Budget: not run yet";
    regEl.innerHTML = `<p class="muted">${escapeHtml(err.message)}</p>`;
  }
}

async function runGhostPopulationPipeline() {
  const noteEl = document.getElementById("ghost-regional-note");
  if (noteEl) noteEl.textContent = "Running offline Ghost Population HMM + 5-fold CAL CV + 30-unit MILP optimiser...";
  try {
    await api("/api/ghost/run", { method: "POST" });
    await loadGhostPopulation();
  } catch (err) {
    if (noteEl) noteEl.textContent = `Pipeline run failed: ${err.message}`;
  }
}

async function uploadGhostZip() {
  const input = document.getElementById("ghost-zip-file");
  const file = input && input.files && input.files[0];
  if (!file) return;
  const noteEl = document.getElementById("ghost-regional-note");
  if (noteEl) noteEl.textContent = `Extracting ${file.name} and running offline Ghost Population HMM + MILP...`;
  const fd = new FormData();
  fd.append("file", file);
  try {
    await api("/api/ghost/upload-zip", { method: "POST", body: fd });
    await loadGhostPopulation();
  } catch (err) {
    if (noteEl) noteEl.textContent = `ZIP upload failed: ${err.message}`;
  } finally {
    input.value = "";
  }
}

async function loadEvaluatorReport() {
  const el = document.getElementById("evaluator-json");
  el.textContent = "Collecting live evaluator audit...";
  const data = await api("/api/system/evaluator-report");
  el.textContent = JSON.stringify(data, null, 2);
}

function renderHumanResult(file, res) {
  window._lastIdentifyResult = res;
  renderSaveChoiceBar(res.observation_id);
  const summaryEl = document.getElementById("human-summary");
  const bioEl = document.getElementById("biogeography-panel");
  const captionEl = document.getElementById("preview-caption");
  const saveBar = document.getElementById("save-choice-bar");
  const allPreds = res.predictions || [];
  const p = allPreds[0] || {};
  const exp = p.explanation || {};
  const diag = exp.diagnostic_report || {};
  const confPct = Math.round((p.confidence_score || 0) * 100);
  const novPct = p.novelty_score != null ? Math.round(p.novelty_score * 100) : null;
  const qualPct = p.quality_score != null ? Math.round(p.quality_score * 100) : null;
  const device = (res.model_runs && res.model_runs[0]?.execution_device) || "cpu";

  const statusPill =
    p.decision_category === "known_species"
      ? `<span class="pill ok">Identified</span>`
      : p.decision_category === "environmental_noise"
      ? `<span class="pill">Background / Noise</span>`
      : `<span class="pill warn">Needs Human Review</span>`;

  const blurPill = exp.blur_enhancement_applied
    ? `<span class="pill ok">Blur-Enhanced</span>`
    : "";
  const passesPill = exp.verification_passes > 1
    ? `<span class="pill ok">${exp.verification_passes}-Pass Verified</span>`
    : "";

  const uniqueDetected = allPreds.filter((x) => x.candidate_species);
  const multiHtml =
    uniqueDetected.length > 1
      ? `<div style="margin:8px 0;padding:10px 12px;border-radius:8px;background:var(--green-soft);border:1px solid var(--border);font-size:0.86rem;">
           <strong class="mono" style="font-size:0.74rem;color:var(--green);">MULTIPLE SPECIES DETECTED (${uniqueDetected.length}):</strong><br/>
           ${uniqueDetected.map((x, idx) => `${idx + 1}. <strong>${escapeHtml(x.candidate_species)}</strong> <em>(${escapeHtml(x.scientific_name || "")})</em> — ${Math.round((x.confidence_score || 0) * 100)}%${x.start_time_sec != null ? ` [${x.start_time_sec}s–${x.end_time_sec}s]` : ""}`).join("<br/>")}
         </div>`
      : "";

  const diagHtml = (diag.why_unidentified_or_flagged || (diag.candidates_eliminated && diag.candidates_eliminated.length))
    ? `<div style="margin:10px 0;padding:10px 12px;border-radius:8px;background:var(--bg-panel);border:1px solid var(--border);font-size:0.82rem;">
         ${diag.why_unidentified_or_flagged ? `<div style="color:var(--amber);margin-bottom:4px;"><strong>Diagnostic Reason:</strong> ${escapeHtml(diag.why_unidentified_or_flagged)}</div>` : ""}
         ${diag.candidates_eliminated && diag.candidates_eliminated.length ? `<div class="muted" style="margin:0;"><strong>Eliminated Candidates:</strong> ${escapeHtml(diag.candidates_eliminated.join(" · "))}</div>` : ""}
       </div>`
    : "";

  const headline = p.candidate_species || (p.decision_category === "environmental_noise" ? "Environmental Background / Noise" : "UNIDENTIFIED — ADDITIONAL EVIDENCE REQUIRED");
  const top5 = exp.top_5_candidates || [];

  summaryEl.innerHTML = `
    <div class="row" style="margin-top:0;">
      ${statusPill}
      ${blurPill}
      ${passesPill}
      <span class="pill">${escapeHtml(res.modality.toUpperCase())} · ${escapeHtml(device.toUpperCase())}</span>
    </div>
    <div class="species-name">${escapeHtml(headline)}</div>
    ${p.scientific_name ? `<div class="sci-name">${escapeHtml(p.scientific_name)}</div>` : ""}
    ${multiHtml}
    <p style="margin:6px 0 10px;font-size:0.92rem;">${escapeHtml(exp.summary || "")}</p>
    ${diagHtml}

    <div class="meter-grid">
      <div>
        <div class="meter-label"><span>Confidence</span><span>${confPct}%</span></div>
        <div class="meter-track"><div class="meter-fill" style="width:${confPct}%"></div></div>
      </div>
      ${novPct !== null ? `<div>
        <div class="meter-label"><span>Unfamiliarity</span><span>${novPct}%</span></div>
        <div class="meter-track"><div class="meter-fill amber" style="width:${novPct}%"></div></div>
      </div>` : ""}
      ${qualPct !== null ? `<div>
        <div class="meter-label"><span>Clarity / Quality</span><span>${qualPct}%</span></div>
        <div class="meter-track"><div class="meter-fill" style="width:${qualPct}%"></div></div>
      </div>` : ""}
    </div>

    ${top5.length ? `<details><summary>Secondary candidates (for research review)</summary><table>
      <thead><tr><th>Candidate</th><th>Match</th></tr></thead>
      <tbody>${top5.slice(0, 5).map((c) => `<tr><td>${c.common_name} <span class="muted">(${c.scientific_name})</span></td><td class="mono">${(c.probability * 100).toFixed(1)}%</td></tr>`).join("")}</tbody>
    </table></details>` : ""}
  `;

  // Render Biogeography, Habitat & Migration card if species recognized
  if (res.biogeography) {
    bioEl.innerHTML = buildBiogeographyHTML(res.biogeography);
  } else {
    bioEl.innerHTML = "";
  }

  // Render visual preview (image + boxes) or audio spectrogram
  const canvas = document.getElementById("identify-canvas");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  if (res.modality === "image" || res.modality === "thermal") {
    const img = new Image();
    img.onload = () => {
      const scale = Math.min(canvas.width / img.width, canvas.height / img.height);
      const dw = img.width * scale, dh = img.height * scale;
      const ox = (canvas.width - dw) / 2, oy = (canvas.height - dh) / 2;
      ctx.drawImage(img, ox, oy, dw, dh);
      const regions = (res.features && (res.features.detected_regions || res.features.hotspot_regions)) || [];
      ctx.lineWidth = 2;
      regions.forEach((r) => {
        const [x1, y1, x2, y2] = r.bbox_norm || [0, 0, 0, 0];
        ctx.strokeStyle = r.source === "yolov8_animal_detector" ? "#a3d9b1" : "#f4c675";
        ctx.strokeRect(ox + x1 * dw, oy + y1 * dh, (x2 - x1) * dw, (y2 - y1) * dh);
      });
    };
    img.src = URL.createObjectURL(file);
    captionEl.textContent = `Observation #${res.observation_id.slice(0, 8)} · ${res.features?.width || "?"}×${res.features?.height || "?"}px`;
  } else if (res.modality === "audio") {
    captionEl.textContent = `Audio #${res.observation_id.slice(0, 8)} · ${res.features?.sample_rate_hz || "?"} Hz · ${res.features?.duration_sec || "?"}s`;
    document.getElementById("spec-obs-id").value = res.observation_id;
    drawSpectrogramIntoCanvas(res.observation_id, canvas);
  }
}

function buildBiogeographyHTML(bio) {
  let cls = "native";
  let statusBadge = `<span class="pill ok">Native to Your Area</span>`;
  if (bio.location_status === "migratory_or_range_edge") {
    cls = "migratory";
    statusBadge = `<span class="pill warn">Possible Migratory / Range-Edge Visitor</span>`;
  } else if (bio.location_status === "outside_natural_range") {
    cls = "outside";
    statusBadge = `<span class="pill alert">Outside Natural Range (~${Math.round(bio.distance_to_native_range_km)} km away)</span>`;
  } else if (bio.location_status === "location_not_provided") {
    cls = "migratory";
    statusBadge = `<span class="pill">Natural Range Info</span>`;
  }

  return `
    <div class="bio-box ${cls}">
      <div class="row" style="margin-top:0;justify-content:space-between;">
        <strong>Habitat, Range &amp; Migration Intelligence</strong>
        ${statusBadge}
      </div>
      <p style="margin:6px 0 8px;font-size:0.9rem;">${bio.location_verdict}</p>
      <p class="muted" style="margin:0 0 8px;">${bio.naturalist_note}</p>
      <div class="bio-meta">
        <div><strong>Where It Lives</strong>${bio.native_regions.join(", ")}</div>
        <div><strong>Natural Habitats</strong>${bio.typical_habitats.join(", ")}</div>
        <div><strong>Migration Pattern</strong>${bio.migration_profile}</div>
        <div><strong>Conservation &amp; Activity</strong>${bio.conservation_status} · ${bio.activity_pattern}</div>
      </div>
    </div>
  `;
}

async function lookupSpeciesRange() {
  const q = document.getElementById("range-species-query").value.trim();
  const out = document.getElementById("range-lookup-result");
  if (!q) return;
  const lat = document.getElementById("user-lat").value;
  const lon = document.getElementById("user-lon").value;
  let url = `/api/ecology/species-lookup?name=${encodeURIComponent(q)}`;
  if (lat && lon) url += `&latitude=${lat}&longitude=${lon}`;
  try {
    const bio = await api(url);
    out.innerHTML = buildBiogeographyHTML(bio);
  } catch (err) {
    out.innerHTML = `<p class="muted">${escapeHtml(err.message)}</p>`;
  }
}

async function loadDashboard() {
  const data = await api("/api/system/dashboard");
  setModeUI(data.connectivity.offline_mode);
  const c = data.counts;
  document.getElementById("dashboard-stats").innerHTML = [
    ["Sightings", c.observations],
    ["Unknown Flagged", c.unknown_observations],
    ["Clusters", c.clusters],
    ["Sensors", c.sensor_devices],
    ["Risk Alerts", c.ecological_risk_events],
  ]
    .map(([l, v]) => `<div class="stat-box"><div class="stat-label">${l}</div><div class="stat-val">${v}</div></div>`)
    .join("");

  const obs = await api("/api/observations?limit=15");
  const el = document.getElementById("recent-observations");
  if (!obs.length) {
    el.innerHTML = `<p class="muted">No sightings yet. Drop a wildlife photo or recording above to begin.</p>`;
    return;
  }
  el.innerHTML = `<table>
    <thead><tr><th>ID</th><th>Type</th><th>File</th><th>Result</th><th>Status</th></tr></thead>
    <tbody>${obs.map((o) => {
      const p = o.predictions[0] || {};
      return `<tr>
        <td class="mono">${escapeHtml(o.id.slice(0, 8))}</td>
        <td class="mono">${escapeHtml(o.modality)}</td>
        <td>${escapeHtml(o.original_source_file || o.data_source)}</td>
        <td>${escapeHtml(p.candidate_species || (p.decision_category || "pending").replace(/_/g, " "))}</td>
        <td>${p.requires_human_review ? '<span class="pill warn">Review</span>' : '<span class="pill ok">Done</span>'}</td>
      </tr>`;
    }).join("")}</tbody>
  </table>`;
}

async function drawSpectrogramIntoCanvas(obsId, canvas) {
  try {
    const data = await api(`/api/observations/${obsId}/spectrogram`);
    if (data.error || !data.matrix) return;
    const ctx = canvas.getContext("2d");
    const mat = data.matrix, rows = mat.length, cols = mat[0].length;
    const cw = canvas.width / cols, ch = canvas.height / rows;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const v = mat[rows - 1 - r][c];
        ctx.fillStyle = `rgb(${Math.floor(v * 80)}, ${Math.floor(v * 215)}, ${Math.floor(60 + v * 110)})`;
        ctx.fillRect(c * cw, r * ch, Math.ceil(cw), Math.ceil(ch));
      }
    }
    return data;
  } catch (_) {}
}

async function loadSpectrogram() {
  const id = document.getElementById("spec-obs-id").value.trim();
  if (!id) return;
  const data = await drawSpectrogramIntoCanvas(id, document.getElementById("spectrogram-canvas"));
  if (data) {
    document.getElementById("spec-meta").textContent = `${data.sample_rate_hz} Hz · ${data.duration_sec}s · Active call regions: ${JSON.stringify(data.detected_vocalization_regions)}`;
  }
}

async function loadEcologyMap() {
  const data = await api("/api/ecology/map");
  document.getElementById("habitat-summary").textContent = `Habitats recorded: ${JSON.stringify(data.habitat_distribution)} · Public coordinate masking: ${data.public_view_coordinate_masking ? "ON" : "OFF"}`;
  const canvas = document.getElementById("habitat-map-canvas");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = "rgba(163, 217, 177, 0.12)";
  for (let x = 0; x <= canvas.width; x += 90) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, canvas.height); ctx.stroke(); }
  for (let y = 0; y <= canvas.height; y += 64) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(canvas.width, y); ctx.stroke(); }

  const plot = (lat, lon, color, r = 5, label = "") => {
    const x = ((lon + 180) / 360) * canvas.width;
    const y = ((90 - lat) / 180) * canvas.height;
    ctx.fillStyle = color;
    ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill();
    if (label) { ctx.fillStyle = "#edf4ef"; ctx.font = "11px monospace"; ctx.fillText(label, x + 8, y + 4); }
  };
  data.observation_markers.forEach((m) => plot(m.latitude, m.longitude, m.is_unknown ? "#f4c675" : "#a3d9b1", 5, m.species_label || ""));
  data.sensor_locations.forEach((s) => plot(s.latitude, s.longitude, "#7dd3fc", 4, s.sensor_id));
  data.risk_events.forEach((e) => { if (e.latitude != null) plot(e.latitude, e.longitude, "#f29b9b", 7, e.event_type); });
}

async function searchConnector() {
  const p = document.getElementById("connector-provider").value;
  const q = document.getElementById("connector-query").value.trim();
  if (!q) return;
  const res = await api(`/api/connectors/${p}/search?q=${encodeURIComponent(q)}`);
  const el = document.getElementById("connector-result");
  el.style.display = "block";
  el.textContent = JSON.stringify(res, null, 2);
}

async function loadResearchCases() {
  const data = await api("/api/research/cases");
  const el = document.getElementById("research-cases-list");
  if (!data.cases.length) {
    el.innerHTML = `<p class="muted">No unfamiliar observations waiting for review.</p>`;
    return;
  }
  el.innerHTML = `<table>
    <thead><tr><th>Case</th><th>Status</th><th>Novelty</th><th>Cluster</th></tr></thead>
    <tbody>${data.cases.map((c) => `<tr>
      <td><strong>${escapeHtml(c.title)}</strong><div class="muted" style="margin:2px 0 0;">${escapeHtml(c.summary || "")}</div></td>
      <td><span class="pill warn">${escapeHtml(c.status)}</span></td>
      <td class="mono">${c.unknown_observation ? (c.unknown_observation.novelty_score * 100).toFixed(0) + "%" : "—"}</td>
      <td class="mono">${c.cluster_id ? escapeHtml(c.cluster_id.slice(0, 8)) : "Unclustered"}</td>
    </tr>`).join("")}</tbody>
  </table>`;
}

async function runClustering(modality) {
  const res = await api("/api/research/cluster", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ modality }),
  });
  const canvas = document.getElementById("cluster-umap-canvas");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const pts = [];
  const palette = ["#a3d9b1", "#7dd3fc", "#f4c675", "#f29b9b", "#c4b5fd"];
  (res.clusters || []).forEach((cl, i) => {
    (cl.points_2d || []).forEach((pt) => pts.push({ ...pt, color: palette[i % palette.length] }));
  });
  if (pts.length) {
    const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
    const minX = Math.min(...xs), maxX = Math.max(...xs) + 1e-6;
    const minY = Math.min(...ys), maxY = Math.max(...ys) + 1e-6;
    pts.forEach((p) => {
      const px = 40 + ((p.x - minX) / (maxX - minX)) * (canvas.width - 80);
      const py = 28 + ((p.y - minY) / (maxY - minY)) * (canvas.height - 56);
      ctx.fillStyle = p.color;
      ctx.beginPath(); ctx.arc(px, py, 6, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#edf4ef"; ctx.font = "11px monospace"; ctx.fillText(p.observation_id.slice(0, 6), px + 8, py + 4);
    });
  }
  loadResearchCases();
}

async function loadSensors() {
  const types = await api("/api/sensors/types");
  const sel = document.getElementById("sensor-type");
  if (!sel.options.length) {
    Object.entries(types).forEach(([k, v]) => {
      const opt = document.createElement("option");
      opt.value = k; opt.textContent = v.label;
      sel.appendChild(opt);
    });
  }
  const devs = await api("/api/sensors/devices");
  document.getElementById("sensor-devices-list").innerHTML = devs.length
    ? `<table><thead><tr><th>Sensor ID</th><th>Type</th><th>Adapter</th><th>Sample Rate</th></tr></thead><tbody>${devs
        .map((d) => `<tr><td class="mono">${escapeHtml(d.sensor_id)}</td><td>${escapeHtml(d.sensor_type)}</td><td class="mono">${escapeHtml(d.adapter_name)}</td><td class="mono">${escapeHtml(d.sample_rate_hz || "—")}</td></tr>`)
        .join("")}</tbody></table>`
    : `<p class="muted">No sensors registered yet.</p>`;
}

async function registerSensor() {
  const payload = {
    sensor_id: document.getElementById("sensor-id").value.trim(),
    sensor_type: document.getElementById("sensor-type").value,
    sample_rate_hz: document.getElementById("sensor-sr").value ? Number(document.getElementById("sensor-sr").value) : null,
    is_physically_connected: false,
  };
  const res = await api("/api/sensors/devices", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  document.getElementById("sensor-result").textContent = `Registered ${res.sensor_id} (${res.adapter_name})`;
  loadSensors();
}

async function importSensorCsv() {
  const f = document.getElementById("sensor-csv-file").files[0];
  if (!f) return;
  const fd = new FormData(); fd.append("file", f);
  const res = await api("/api/sensors/import-csv", { method: "POST", body: fd });
  document.getElementById("sensor-result").textContent = `Imported ${res.imported_count} sensor readings.`;
  loadSensors();
}

async function analyzeRisks() {
  const res = await api("/api/ecology/risks/analyze", { method: "POST" });
  document.getElementById("risk-events-list").innerHTML = res.events.length
    ? res.events.map((e) => `<div class="bio-box outside"><strong>${escapeHtml(e.event_type)}</strong> (${escapeHtml(e.severity)})<div class="muted">${escapeHtml(e.evidence_summary)}</div></div>`).join("")
    : `<p class="muted">No anomalous risk events detected from current sensor readings.</p>`;
}

async function runFusion() {
  const id = document.getElementById("fuse-obs-id").value.trim();
  const t = document.getElementById("fuse-time-tol").value;
  const d = document.getElementById("fuse-dist-tol").value;
  const res = await api(`/api/observations/${id}/fuse?time_tolerance_sec=${t}&distance_tolerance_m=${d}`, { method: "POST" });
  const el = document.getElementById("fusion-result");
  el.style.display = "block";
  el.textContent = JSON.stringify(res, null, 2);
}

async function loadSystem() {
  const models = await api("/api/system/models");
  document.getElementById("models-list").innerHTML = `<table>
    <thead><tr><th>Model</th><th>Device</th><th>Status</th></tr></thead>
    <tbody>${models.map((r) => {
      const m = r.model_info || {};
      return `<tr><td><strong>${escapeHtml(m.model_name)}</strong><div class="muted" style="margin:0;font-size:0.78rem;">${escapeHtml(m.version)}</div></td>
        <td class="mono">${escapeHtml((m.execution_device || "cpu").toUpperCase())}</td>
        <td><span class="pill ${m.is_fallback ? "warn" : "ok"}">${m.is_fallback ? "Fallback" : "Active"}</span></td></tr>`;
    }).join("")}</tbody></table>`;

  const hc = await api("/api/system/adaption/health");
  document.getElementById("adaption-health").textContent = hc.note || "Ready";

  const bkps = await api("/api/system/backups");
  document.getElementById("backups-list").innerHTML = bkps.length
    ? `<table><thead><tr><th>Archive</th><th>Size</th></tr></thead><tbody>${bkps
        .map((b) => `<tr><td class="mono" style="font-size:0.75rem;">${escapeHtml(b.backup_path.split(/[\\/]/).pop())}</td><td class="mono">${escapeHtml(b.size_bytes)} B</td></tr>`)
        .join("")}</tbody></table>`
    : `<p class="muted">No backups created yet.</p>`;
}

async function exportAdaptionDataset() {
  const data = await api("/api/system/adaption/export-dataset");
  document.getElementById("adaption-health").textContent = `Exported ${data.record_count} Research Centre case(s) in JSONL-ready format (kept local until upload approved).`;
}

async function submitAdaptionExperiment() {
  const nameEl = document.getElementById("adaption-exp-name");
  const approveEl = document.getElementById("adaption-approve");
  const out = document.getElementById("adaption-exp-result");
  const expName = (nameEl && nameEl.value.trim()) || `ooty_adaption_${Date.now()}`;
  const approved = Boolean(approveEl && approveEl.checked);
  out.style.display = "block";
  out.textContent = "Submitting Adaption AI workflow...";
  try {
    const res = await api("/api/system/adaption/experiments", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        experiment_name: expName,
        task_type: "tabular_classification",
        user_upload_approved: approved,
        config: { source: "beyond_the_canopy_ui" },
      }),
    });
    out.textContent = JSON.stringify(res, null, 2);
  } catch (err) {
    out.textContent = `Adaption AI error: ${err.message}`;
  }
}

async function discoverDataset() {
  const p = document.getElementById("ds-path").value.trim();
  if (!p) return;
  const res = await api("/api/system/datasets/discover", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ root_path: p }),
  });
  const el = document.getElementById("dataset-discover-result");
  el.style.display = "block";
  el.textContent = JSON.stringify(res.manifest, null, 2);
}

async function createBackup() {
  await api("/api/system/backups", { method: "POST" });
  loadSystem();
}

async function trainCustomDataset() {
  const path = document.getElementById("train-ds-path").value.trim();
  const modality = document.getElementById("train-modality").value;
  const out = document.getElementById("train-result");
  if (!path) {
    alert("Please enter a local dataset folder or manifest CSV/JSONL path.");
    return;
  }
  out.style.display = "block";
  out.textContent = "Extracting embeddings on GPU and training calibrated specialist head...";
  try {
    const res = await api("/api/system/training/adapt-dataset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dataset_path: path, modality, auto_promote: true }),
    });
    out.textContent = JSON.stringify(res, null, 2);
  } catch (err) {
    out.textContent = `Training error: ${err.message}`;
  }
}

function renderSaveChoiceBar(obsId) {
  const bar = document.getElementById("save-choice-bar");
  if (!bar || !obsId) return;
  bar.innerHTML = `
    <div style="font-size:0.86rem;">
      <strong>Save this sighting to your history?</strong>
      <span class="muted" style="margin-left:6px;">Choose whether to keep or discard this comparison, or download the full report.</span>
    </div>
    <div class="row" style="margin:0;">
      <button class="btn primary sm" onclick="keepCurrentSighting()">Yes, Keep Saved</button>
      <button class="btn secondary sm" onclick="discardCurrentSighting('${escapeHtml(obsId)}')">No, Discard</button>
      <button class="btn secondary sm" onclick="downloadCurrentReport('json')">Download JSON</button>
      <button class="btn secondary sm" onclick="downloadCurrentReport('csv')">Download CSV</button>
    </div>
  `;
}

function keepCurrentSighting() {
  const bar = document.getElementById("save-choice-bar");
  if (bar) {
    bar.innerHTML = `
      <span class="pill ok">Saved to Field Sightings history</span>
      <div class="row" style="margin:0;">
        <button class="btn secondary sm" onclick="downloadCurrentReport('json')">Download JSON</button>
        <button class="btn secondary sm" onclick="downloadCurrentReport('csv')">Download CSV</button>
      </div>
    `;
  }
}

async function discardCurrentSighting(obsId) {
  try {
    await api(`/api/observations/${encodeURIComponent(obsId)}`, { method: "DELETE" });
    const bar = document.getElementById("save-choice-bar");
    if (bar) {
      bar.innerHTML = `<span class="pill warn">Discarded — removed from Field Sightings history</span>`;
    }
    loadDashboard();
  } catch (err) {
    alert(`Could not discard sighting: ${err.message}`);
  }
}

async function clearObservationHistory() {
  if (!confirm("Clear all saved sightings and history from the local database?")) return;
  try {
    await api("/api/observations", { method: "DELETE" });
    loadDashboard();
  } catch (err) {
    alert(`Failed to clear history: ${err.message}`);
  }
}

function downloadCurrentReport(format) {
  const res = window._lastIdentifyResult;
  if (!res) return;
  const obsId = (res.observation_id || "report").slice(0, 8);
  let blob, filename;
  if (format === "csv") {
    const preds = res.predictions || [];
    const header = "observation_id,modality,species,scientific_name,decision_category,confidence,novelty,quality,start_sec,end_sec\n";
    const rows = preds.map((p) => [
      res.observation_id || "",
      res.modality || "",
      `"${String(p.candidate_species || "").replace(/"/g, '""')}"`,
      `"${String(p.scientific_name || "").replace(/"/g, '""')}"`,
      p.decision_category || "",
      p.confidence_score ?? "",
      p.novelty_score ?? "",
      p.quality_score ?? "",
      p.start_time_sec ?? "",
      p.end_time_sec ?? "",
    ].join(",")).join("\n");
    blob = new Blob([header + rows], { type: "text/csv;charset=utf-8;" });
    filename = `beyond_the_canopy_${obsId}.csv`;
  } else {
    blob = new Blob([JSON.stringify(res, null, 2)], { type: "application/json" });
    filename = `beyond_the_canopy_${obsId}.json`;
  }
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

loadDashboard();
