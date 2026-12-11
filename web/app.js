const $ = (id) => document.getElementById(id);
const regions = {
  GOOD_SHOT: { name: 'Good shot', style: 'good', color: '#006633' },
  NOT_GOOD_SHOT: { name: 'Not good shot', style: 'bad', color: '#C2410C' },
  OUT_OF_DISTRIBUTION: { name: 'Out of distribution', style: 'ood', color: '#54008B' },
  extraction_failure: { name: 'No placement', style: 'none', color: '#52605A' },
};
const state = { clips: [], selected: 0, page: 0, batch: null, missingVideos: 0, dots: [], file: null, preview: null };
const runtime = { mode: 'local', backendUrl: '' };
const PAGE_SIZE = 10;
const telemetryCache = new Map();

const apiUrl = (path) => (!path || /^https?:\/\//i.test(path) || !runtime.backendUrl ? path : `${runtime.backendUrl}${path}`);

const region = (row) => regions[row?.region || row?.status] ?? regions.extraction_failure;
const fixed = (value, digits = 2) => Number.isFinite(value) ? value.toFixed(digits) : '—';
const percent = (value) => Number.isFinite(value) ? `${(100 * value).toFixed(1)}%` : '—';
const coords = (row) => row.umap_coordinates?.map((value) => fixed(value)).join(', ') ?? '—';
const escape = (value) => String(value ?? '').replace(/[&<>"']/g, (char) => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
})[char]);

async function loadRuntime() {
  try {
    const response = await fetch('/api/runtime');
    if (!response.ok) return;
    const info = await response.json();
    if (info?.mode) runtime.mode = info.mode;
    if (info?.backendUrl) runtime.backendUrl = String(info.backendUrl).replace(/\/+$/, '');
    const badgeEl = $('runtime-badge');
    if (badgeEl) {
      const label = runtime.mode === 'cloud'
        ? 'Cloud GPU runtime · Zero fabrication'
        : runtime.mode === 'archive'
          ? 'Archive preview · Connect GPU worker'
          : 'Local runtime · Zero fabrication';
      badgeEl.innerHTML = `<span aria-hidden="true"></span>${label}`;
    }
    const savedMap = $('saved-map');
    if (savedMap) savedMap.href = apiUrl('/media/map');
  } catch (_) {
    // Local dashboard server does not expose /api/runtime; keep relative paths.
  }
}

async function request(path, options) {
  const response = await fetch(apiUrl(path), options);
  const data = await response.json();
  if (!response.ok) {
    const error = new Error(data.error ?? 'Request failed.');
    error.missingVideos = data.missing_videos;
    throw error;
  }
  return data;
}

function showMessage(id, text, failed = false) {
  const target = $(id);
  target.textContent = text;
  target.hidden = !text;
  target.classList.toggle('error', failed);
}

function badge(row) {
  const { style, name } = region(row);
  return `<span class="badge ${style}">${name}</span>`;
}

function scores(row) {
  const probabilities = row.class_probabilities;
  const neighbors = row.neighbors.map((item) =>
    `<li>${escape(item.clip_id)} · ${escape(item.label)} · ${fixed(item.cosine, 3)}</li>`).join('');
  return `${row.region === 'OUT_OF_DISTRIBUTION' ? '<p>This clip is outside the training reference range. A quality grade was withheld.</p>' : ''}<div class="readout"><div>Good probability<strong>${percent(probabilities.good)}</strong></div>
    <div>Not good probability<strong>${percent(probabilities.not_good)}</strong></div>
    <div>UMAP coordinates<strong>${coords(row)}</strong></div>
    <div>OOD distance / cutoff<strong>${fixed(row.ood_distance, 3)} / ${fixed(row.ood_threshold, 3)}</strong></div></div>
    <details class="neighbors"><summary>Scoring details</summary><p>The model calls a shot not good at ${percent(row.not_good_probability_threshold)} or above, within the OOD cutoff. Centroid cosine similarities are ${fixed(row.centroid_cosine_similarities?.good, 3)} for good and ${fixed(row.centroid_cosine_similarities?.not_good, 3)} for not good. Decision uses the 128D L2-normalized embedding; the 2D UMAP map is visualization-only.</p></details>
    <details class="neighbors"><summary>Nearest training references (${row.neighbors.length})</summary><ol>${neighbors}</ol></details>`;
}

function plotLink(row) {
  return apiUrl(state.batch ? `/api/jobs/${state.batch}/plots/${String(row.index).padStart(6, '0')}.png`
    : `/media/${row.index}/plot`);
}

function drawDetail() {
  const row = state.clips[state.selected];
  if (!row) return;
  const playbackUrl = apiUrl(`/media/${row.index}/playback`);
  const videoDownloadUrl = row.video ? apiUrl(row.video) : null;
  const poseUrl = row.pose ? apiUrl(row.pose) : null;
  const playable = row.video
    ? `<video class="frame" controls playsinline preload="none" src="${playbackUrl}"${poseUrl ? ` poster="${poseUrl}"` : ''}></video>`
    : '<p>Video unavailable in this checkout. Archived telemetry and scores are shown below.</p>';
  $('detail').innerHTML = `<h2>Clip ${row.index + 1} of ${state.clips.length}</h2>
    <div class="clip-title">${escape(row.clip_id)}</div>${badge(row)}${playable}
    <div class="detail-links">${videoDownloadUrl ? `<a href="${videoDownloadUrl}" download="${escape(row.clip_id)}.mp4">Save video</a>` : ''}
    ${row.status === 'ok' ? `<a href="${plotLink(row)}" target="_blank" rel="noopener">Individual UMAP plot</a>` : ''}
    ${poseUrl ? `<a href="${poseUrl}" target="_blank" rel="noopener">Contact SAM mesh</a>` : ''}
    <a id="saved-analysis" hidden>Saved analysis</a></div>
    ${row.status === 'ok' ? scores(row) : `<p>${escape(row.error)}</p>`}`;
  linkSavedAnalysis();
  mountStudio($('eval-studio'), {
    row,
    telemetryUrl: row.telemetry ? apiUrl(row.telemetry) : null,
    videoUrl: row.video ? playbackUrl : null,
    poseUrl,
  });
}

function filteredClips() {
  const query = $('search').value.trim().toLowerCase();
  const filter = $('filter').value;
  return state.clips.filter((clip) => (!filter || filter === (clip.region || clip.status)) &&
    (!query || `${clip.clip_id} ${clip.group} ${clip.stroke_type}`.toLowerCase().includes(query)));
}

function drawRows() {
  const filtered = filteredClips();
  const pages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  state.page = Math.min(state.page, pages - 1);
  $('matching').textContent = `${filtered.length} of ${state.clips.length} clips`;
  $('page-number').textContent = `${state.page + 1} / ${pages}`;
  $('prev').disabled = state.page === 0;
  $('next').disabled = state.page + 1 === pages;
  $('rows').innerHTML = filtered.slice(state.page * PAGE_SIZE, (state.page + 1) * PAGE_SIZE).map((row) =>
    `<tr${row.index === state.selected ? ' class="chosen"' : ''}>
     <td><button class="clip-button" title="${escape(row.clip_id)}" data-index="${row.index}">${escape(row.clip_id)}</button></td>
     <td>${row.label === 'good' ? 'Good' : row.label === 'not_good' ? 'Not good' : 'Ungraded'}</td>
     <td>${badge(row)}</td><td class="mono">${coords(row)}</td></tr>`).join('') || '<tr><td colspan="4">No clips match the current filters.</td></tr>';
}

function drawMap() {
  const canvas = $('map');
  if (!canvas) return;
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if (!width || !height) return;
  const scale = window.devicePixelRatio || 1;
  canvas.width = width * scale;
  canvas.height = height * scale;
  const ctx = canvas.getContext('2d');
  ctx.scale(scale, scale);
  const placed = state.clips.filter((row) => row.umap_coordinates);
  if (!placed.length) return;
  const xs = placed.map((row) => row.umap_coordinates[0]), ys = placed.map((row) => row.umap_coordinates[1]);
  const x0 = Math.floor(Math.min(...xs)) - 1, x1 = Math.ceil(Math.max(...xs)) + 1;
  const y0 = Math.floor(Math.min(...ys)) - 1, y1 = Math.ceil(Math.max(...ys)) + 1;
  const xAt = (x) => 42 + (width - 65) * (x - x0) / (x1 - x0);
  const yAt = (y) => height - 39 - (height - 58) * (y - y0) / (y1 - y0);
  ctx.font = '11px ui-monospace, monospace';
  ctx.fillStyle = '#4A5E52';
  ctx.strokeStyle = 'rgba(0, 102, 51, 0.14)';
  ctx.textAlign = 'center';
  for (let i = 0; i <= 5; i++) {
    const x = x0 + i * (x1 - x0) / 5, dx = xAt(x);
    ctx.beginPath(); ctx.moveTo(dx, yAt(y0)); ctx.lineTo(dx, yAt(y1)); ctx.stroke();
    ctx.fillText(fixed(x, 0), dx, height - 22);
  }
  ctx.textAlign = 'right';
  for (let i = 0; i <= 4; i++) {
    const y = y0 + i * (y1 - y0) / 4, dy = yAt(y);
    ctx.beginPath(); ctx.moveTo(xAt(x0), dy); ctx.lineTo(xAt(x1), dy); ctx.stroke();
    ctx.fillText(fixed(y, 0), 33, dy + 4);
  }
  ctx.textAlign = 'center'; ctx.fillText('UMAP 1', width / 2, height - 6);
  ctx.save(); ctx.translate(12, height / 2); ctx.rotate(-Math.PI / 2); ctx.fillText('UMAP 2', 0, 0); ctx.restore();
  const matching = new Set(filteredClips().map((row) => row.index));
  state.dots = [];
  for (const row of [...placed.filter((item) => item.index !== state.selected), ...placed.filter((item) => item.index === state.selected)]) {
    const x = xAt(row.umap_coordinates[0]), y = yAt(row.umap_coordinates[1]);
    const selected = row.index === state.selected;
    const visible = matching.has(row.index) || selected;
    ctx.globalAlpha = visible ? 0.88 : 0.16;
    ctx.fillStyle = region(row).color;
    ctx.beginPath(); ctx.arc(x, y, selected ? 6.5 : 3.8, 0, 2 * Math.PI); ctx.fill();
    if (selected) { ctx.strokeStyle = '#13261C'; ctx.lineWidth = 2; ctx.stroke(); }
    if (visible) state.dots.push({ x, y, index: row.index });
  }
}

function selectClip(index) {
  state.selected = index;
  const position = filteredClips().findIndex((row) => row.index === index);
  if (position >= 0) state.page = Math.floor(position / PAGE_SIZE);
  drawDetail(); drawRows(); drawMap();
}

function renderEvaluation(report, batch = null) {
  state.clips = report.clips;
  state.batch = batch;
  state.page = 0;
  $('saved-map').hidden = Boolean(batch);
  const manifest = $('test-manifest');
  manifest.hidden = !report.test_manifest;
  if (report.test_manifest) manifest.href = apiUrl(report.test_manifest);
  const download = $('download-report');
  download.href = apiUrl(batch ? `/api/jobs/${batch}/evaluation.json` : '/downloads/evaluation.json');
  download.hidden = false;
  const groups = new Set(state.clips.map((row) => row.group)).size;
  const available = state.clips.filter((row) => row.video).length;
  const missing = state.clips.length - available;
  $('test-set-summary').textContent = `${state.clips.length} held-out videos across ${groups} recording groups. ${available} available for playback.`;
  setMissingVideos(missing);
  const counts = state.clips.reduce((result, row) => {
    const key = row.region || row.status;
    result[key] = (result[key] ?? 0) + 1;
    return result;
  }, {});
  $('metrics').innerHTML = [[report.summary.count, 'Clips tested', 'none'],
    ...Object.keys(regions).map((key) => [counts[key] ?? 0, regions[key].name, regions[key].style])]
    .map(([count, title, style]) => `<div class="metric ${style}"><strong>${count}</strong><span>${title}</span></div>`).join('');
  $('legend').innerHTML = Object.entries(regions).map(([key, { name, style }]) =>
    `<span class="legend-item"><i class="swatch ${style}"></i>${name} (${counts[key] ?? 0})</span>`).join('');
  selectClip(0);
}

function setMissingVideos(missing) {
  state.missingVideos = missing;
  $('batch').disabled = Boolean(missing);
  $('rerun-help').hidden = !missing;
  $('rerun-help').textContent = missing ? `Restore the ${missing} missing videos to rerun the full set.` : '';
}

/* ---------------- Explainability Studio ---------------- */

const SKELETON_EDGES = [
  ['l_shoulder', 'r_shoulder', 'torso'],
  ['l_shoulder', 'l_hip', 'torso'],
  ['r_shoulder', 'r_hip', 'torso'],
  ['l_hip', 'r_hip', 'torso'],
  ['l_hip', 'l_knee', 'leg'],
  ['l_knee', 'l_ankle', 'leg'],
  ['r_hip', 'r_knee', 'leg'],
  ['r_knee', 'r_ankle', 'leg'],
  ['l_shoulder', 'l_elbow', 'l_arm'],
  ['l_elbow', 'l_wrist', 'l_arm'],
  ['r_shoulder', 'r_elbow', 'r_arm'],
  ['r_elbow', 'r_wrist', 'r_arm'],
];

function heatmapColor(t) {
  const c = Math.max(0, Math.min(1, t));
  if (c < 0.35) {
    const u = c / 0.35;
    return [Math.round(30 * (1 - u) + 6 * u), Math.round(41 * (1 - u) + 182 * u), Math.round(90 * (1 - u) + 212 * u)];
  }
  if (c < 0.72) {
    const u = (c - 0.35) / 0.37;
    return [Math.round(6 * (1 - u) + 250 * u), Math.round(182 * (1 - u) + 204 * u), Math.round(212 * (1 - u) + 21 * u)];
  }
  const u = (c - 0.72) / 0.28;
  return [Math.round(250 * (1 - u) + 249 * u), Math.round(204 * (1 - u) + 65 * u), Math.round(21 * (1 - u) + 68 * u)];
}

function patchRange(frames) {
  let min = Infinity, max = -Infinity;
  for (const frame of frames) {
    for (const row of frame.dino?.patch_l2_norms || []) {
      for (const val of row) {
        if (val < min) min = val;
        if (val > max) max = val;
      }
    }
  }
  if (!Number.isFinite(min) || max <= min) return [0, 1];
  return [min, max];
}

function drawPatchHeatmap(ctx, norms, x, y, w, h, range, alpha) {
  if (!norms?.length || !norms[0]?.length || alpha <= 0) return;
  const rows = norms.length, cols = norms[0].length;
  const [min, max] = range;
  const off = document.createElement('canvas');
  off.width = cols; off.height = rows;
  const octx = off.getContext('2d');
  const imgData = octx.createImageData(cols, rows);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const t = (norms[r][c] - min) / (max - min);
      const [rr, gg, bb] = heatmapColor(t);
      const idx = (r * cols + c) * 4;
      imgData.data[idx] = rr;
      imgData.data[idx + 1] = gg;
      imgData.data[idx + 2] = bb;
      imgData.data[idx + 3] = Math.round((0.25 + 0.75 * t) * 255 * alpha);
    }
  }
  octx.putImageData(imgData, 0, 0);
  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(off, x, y, w, h);
  ctx.strokeStyle = 'rgba(167, 139, 250, 0.75)';
  ctx.lineWidth = 1.25;
  ctx.setLineDash([4, 3]);
  ctx.strokeRect(x, y, w, h);
  ctx.restore();
}

function buildCourtModule(telemetry, note) {
  const c = telemetry?.court;
  if (!c?.detected) return buildCourtSvgNotice(c?.reason || note);
  const contactText = c.contact_pos_m
    ? `(${c.contact_pos_m[0].toFixed(2)}, ${c.contact_pos_m[1].toFixed(2)})m`
    : 'n/a';
  return `<article class="panel">
    <header><div><h2>Top-Down Tactical Court View</h2><p>ITF 10.97m × 23.77m homography projection · player tracking (no ball detector)</p></div></header>
    <div class="court-body">
      <canvas class="court-canvas" data-el="court-canvas"></canvas>
      <div class="narrative-kv court-stats">
        <span class="kv-pill">Half: ${escape(c.hitter_side || '—')}</span>
        <span class="kv-pill">Contact: ${contactText}</span>
        <span class="kv-pill">Travel: ${fixed(c.distance_covered_m, 2)}m</span>
        <span class="kv-pill">Locks: ${c.locked_frames}/${c.total_frames}</span>
        <span class="pill-muted">Ball tracking: Unavailable</span>
      </div>
      <div class="court-foot" style="font-size:0.74rem;color:var(--muted);text-align:center" data-el="court-probe">Click a projected trajectory dot to scrub to that sampled frame</div>
    </div>
  </article>`;
}

function buildCourtSvgNotice(note) {
  return `<article class="panel">
    <header><div><h2>Top-Down Tactical Court View</h2><p>2D court-line projection &amp; ball flight</p></div></header>
    <div class="court-body">
      <div class="court-blueprint">
        <svg viewBox="0 0 220 340" aria-hidden="true">
          <rect x="20" y="20" width="180" height="300" fill="none" stroke="#006633" stroke-width="2.5"/>
          <line x1="42" y1="20" x2="42" y2="320" stroke="#006633" stroke-width="1.8"/>
          <line x1="178" y1="20" x2="178" y2="320" stroke="#006633" stroke-width="1.8"/>
          <line x1="20" y1="170" x2="200" y2="170" stroke="#54008B" stroke-width="2.8"/>
          <line x1="42" y1="90" x2="178" y2="90" stroke="#006633" stroke-width="1.8"/>
          <line x1="42" y1="250" x2="178" y2="250" stroke="#006633" stroke-width="1.8"/>
          <line x1="110" y1="90" x2="110" y2="250" stroke="#006633" stroke-width="1.8"/>
        </svg>
        <div class="court-notice">
          <strong>UNAVAILABLE IN CURRENT PIPELINE</strong>
          <p>${escape(note)}</p>
        </div>
      </div>
    </div>
  </article>`;
}

function buildNarrativeCards(row, telemetry) {
  const r = telemetry?.classification_rationale || (row?.status === 'ok' ? {
    region: row.region,
    class_probabilities: row.class_probabilities,
    not_good_probability_threshold: row.not_good_probability_threshold,
    centroid_cosine_similarities: row.centroid_cosine_similarities,
    centroid_margin: row.centroid_cosine_similarities
      ? row.centroid_cosine_similarities.good - row.centroid_cosine_similarities.not_good : null,
    ood_distance: row.ood_distance,
    ood_threshold: row.ood_threshold,
    ood_k: row.ood_k,
    neighbors: row.neighbors || [],
  } : null);

  let sceneHtml, visualHtml, bioHtml, classHtml;
  if (telemetry) {
    const frames = telemetry.frames || [];
    const ph = telemetry.phases || {};
    const contactPos = ph.sample_positions?.contact ?? 0;
    const contactF = frames[contactPos] || frames[0];
    const coverages = frames.map((f) => f.hitter_mesh_coverage_ratio || 0);
    const avgCov = coverages.length ? coverages.reduce((a, b) => a + b, 0) / coverages.length : 0;
    const box = contactF?.hitter_bbox_xyxy || [0, 0, 0, 0];
    const interpCount = frames.filter((f) => f.interpolated_box).length;
    const otherTracks = new Set(frames.flatMap((f) => (f.other_person_bboxes || []).map((o) => o.track_id))).size;
    const courtKvs = telemetry.court?.detected
      ? `<span class="kv-pill">Court lines: ${telemetry.court.locked_frames}/${telemetry.court.total_frames}</span><span class="kv-pill">Travel: ${fixed(telemetry.court.distance_covered_m, 2)}m</span>`
      : '<span class="kv-pill">Court homography: N/A</span>';
    sceneHtml = `<p>Tracked hitter isolated at <span class="mono">${Math.round(box[2] - box[0])}×${Math.round(box[3] - box[1])}px</span> at contact with projected SAM 3D Body mesh covering <span class="mono">${(avgCov * 100).toFixed(2)}%</span> of the frame on average. <span class="mono">${otherTracks}</span> competing SSDLite person track(s) were filtered out; <span class="mono">${interpCount}</span> box(es) were linearly bridged.${telemetry.court?.detected && telemetry.court.contact_pos_m ? ` ITF court ground position at contact is <span class="mono">(${telemetry.court.contact_pos_m[0].toFixed(2)}m, ${telemetry.court.contact_pos_m[1].toFixed(2)}m)</span> (${escape(telemetry.court.hitter_side)} half).` : ''}</p>
      <div class="narrative-kv"><span class="kv-pill">Mesh: SAM 3D Body</span><span class="kv-pill">Detector: SSDLite person</span>${courtKvs}<span class="kv-pill">Racket/Ball masks: N/A</span></div>`;

    const q = contactF?.dino?.pooled_2x2_norms;
    const qNames = ['Upper-Left', 'Upper-Right', 'Lower-Left', 'Lower-Right'];
    let topQuad = 'n/a', qMax = -1;
    if (q?.length === 2) {
      [q[0][0], q[0][1], q[1][0], q[1][1]].forEach((val, idx) => {
        if (val > qMax) { qMax = val; topQuad = `${qNames[idx]} (${val.toFixed(2)})`; }
      });
    }
    const simM = telemetry.dinov3_similarity?.matrix || [];
    let minOff = 1.0, maxOff = -1.0;
    simM.forEach((rowArr, i) => rowArr.forEach((v, j) => {
      if (i !== j) { if (v < minOff) minOff = v; if (v > maxOff) maxOff = v; }
    }));
    visualHtml = `<p>DINOv3 layer <span class="mono">${contactF?.dino?.layer ?? '—'}</span> (<span class="mono">${(contactF?.dino?.grid_hw || [0, 0]).join('×')}</span> patch grid inside hitter crop) peaked in the <strong>${escape(topQuad)}</strong> quadrant at contact. Across the sequence, normalized CLS cosine similarities spanned <span class="mono">${fixed(minOff, 3)} → ${fixed(maxOff, 3)}</span>.</p>
      <div class="narrative-kv"><span class="kv-pill">4-Phase Spatial + CLS fused</span><span class="kv-pill">CLS temporal cosine</span></div>`;

    const fNums = ph.frame_numbers || {};
    const maxL = Math.max(...frames.map((f) => f.pose_mhr70?.wrist_speed_l ?? 0), 0);
    const maxR = Math.max(...frames.map((f) => f.pose_mhr70?.wrist_speed_r ?? 0), 0);
    const dominantArm = maxR >= maxL ? `Right wrist (${maxR.toFixed(2)} torso/s)` : `Left wrist (${maxL.toFixed(2)} torso/s)`;
    bioHtml = `<p>Phase timeline resolved via <span class="mono">${escape(ph.method)}</span>: Prep <span class="mono">f${fNums.preparation ?? '—'}</span> → Load <span class="mono">f${fNums.load ?? '—'}</span> → Contact <span class="mono">f${fNums.contact ?? '—'}</span> → Follow <span class="mono">f${fNums.follow_through ?? '—'}</span>. Peak wrist velocity came from the <strong>${escape(dominantArm)}</strong>, with contact torso twist cos <span class="mono">${fixed(contactF?.pose_mhr70?.torso_twist_cos, 3)}</span>.</p>
      <div class="narrative-kv"><span class="kv-pill">Swing score: ${fixed(ph.swing_score, 2)}</span><span class="kv-pill">Excursion: ${fixed(ph.arm_excursion, 2)}</span><span class="kv-pill">Flow motion: ${fixed(ph.hitter_image_motion, 2)}</span></div>`;
  } else {
    sceneHtml = `<p>Per-frame SAM 3D Body meshes and SSDLite detections were not archived in this pre-computed run. ${row?.pose ? 'The saved contact pose overlay is shown above.' : ''}</p>
      <div class="narrative-kv"><span class="kv-pill">Per-frame masks: Unavailable (archive)</span></div>`;
    visualHtml = `<p>DINOv3 per-frame patch norms and temporal similarity matrices are captured on live uploads and test-set reruns, not in the static v4.2 archive.</p>
      <div class="narrative-kv"><span class="kv-pill">Patch grid: Unavailable (archive)</span></div>`;
    bioHtml = `<p>Stroke phase indices and frame-by-frame MHR70 wrist velocity curves require full video telemetry from a live analysis pass.</p>
      <div class="narrative-kv"><span class="kv-pill">Kinematics trace: Unavailable (archive)</span></div>`;
  }

  if (r) {
    const oodPass = r.ood_distance <= r.ood_threshold;
    const topNb = r.neighbors?.[0];
    classHtml = `<p>In 128D L2-normalized metric space, cosine to <strong>good</strong> centroid is <span class="mono">${fixed(r.centroid_cosine_similarities?.good, 3)}</span> vs <strong>not_good</strong> <span class="mono">${fixed(r.centroid_cosine_similarities?.not_good, 3)}</span> (margin <span class="mono">${fixed(r.centroid_margin, 3)}</span>). Calibrated <span class="mono">not_good</span> probability is <span class="mono">${percent(r.class_probabilities?.not_good)}</span> (cutoff <span class="mono">${percent(r.not_good_probability_threshold)}</span>). Deep k-NN OOD distance (<span class="mono">k=${r.ood_k}</span>) is <span class="mono">${fixed(r.ood_distance, 3)}</span> vs threshold <span class="mono">${fixed(r.ood_threshold, 3)}</span> (${oodPass ? 'in-distribution' : 'exceeds OOD cutoff'}). Closest reference: <span class="mono">${escape(topNb?.clip_id || 'none')}</span> (${escape(topNb?.label || '—')}, cos <span class="mono">${fixed(topNb?.cosine, 3)}</span>).</p>
      <div class="narrative-kv"><span class="kv-pill">Region: ${escape(r.region)}</span><span class="kv-pill">P(good): ${percent(r.class_probabilities?.good)}</span></div>`;
  } else {
    classHtml = `<p>Classification could not run: <span class="mono">${escape(row?.error || 'extraction failure')}</span>.</p>`;
  }

  return `<article class="panel">
    <header><div><h2>How AI Sees This Shot</h2><p>Dynamic evidence breakdown strictly computed from pipeline tensors &amp; metric outputs</p></div></header>
    <div class="narrative-grid">
      <div class="narrative-card"><h3><span class="dot cyan"></span>Scene Parsing (SAM 3D Body)</h3>${sceneHtml}</div>
      <div class="narrative-card"><h3><span class="dot violet"></span>Visual Representation (DINOv3)</h3>${visualHtml}</div>
      <div class="narrative-card"><h3><span class="dot emerald"></span>Biomechanics &amp; Shot Phases</h3>${bioHtml}</div>
      <div class="narrative-card"><h3><span class="dot" style="background:var(--amber)"></span>128D Classification Rationale</h3>${classHtml}</div>
    </div>
  </article>`;
}

async function mountStudio(host, { row, telemetryUrl, videoUrl, poseUrl }) {
  if (!host) return;
  if (host._stopTimer) host._stopTimer();
  if (!row || row.status !== 'ok') {
    host.innerHTML = `<div class="studio-shell">
      <div class="studio-banner"><span>Explainability telemetry unavailable for failed clip (${escape(row?.error || 'extraction failure')}).</span></div>
      ${buildNarrativeCards(row, null)}
    </div>`;
    return;
  }

  let telemetry = null;
  if (telemetryUrl) {
    if (telemetryCache.has(telemetryUrl)) {
      telemetry = telemetryCache.get(telemetryUrl);
    } else {
      host.innerHTML = '<div class="studio-banner">Loading real SAM 3D Body + DINOv3 intermediate tensors…</div>';
      try {
        const res = await fetch(telemetryUrl);
        if (res.ok) {
          telemetry = await res.json();
          telemetryCache.set(telemetryUrl, telemetry);
        }
      } catch (_) { /* handled cleanly below */ }
    }
  }

  if (!telemetry || !telemetry.frames?.length) {
    host.innerHTML = `<div class="studio-shell">
      <div class="studio-banner">
        <span><strong>Archived summary view:</strong> Per-frame SAM meshes, DINOv3 patch maps, and MHR70 joint timelines are not present in pre-generated v4.2 archive rows. Upload this clip or run <em>Rerun test set</em> to compute full frame-by-frame telemetry.</span>
      </div>
      <div class="studio-grid-mid">
        ${buildCourtSvgNotice('No 2D court-line homography or ball tracking is implemented in this pipeline; archived clip also lacks per-frame box telemetry.')}
        <article class="panel"><header><div><h2>Archived Contact Overlay</h2><p>Saved SAM 3D Body mesh at detected contact frame</p></div></header>
          <div style="padding:16px">${poseUrl ? `<img class="analysis-frame" style="width:100%;max-height:260px;object-fit:contain;border-radius:8px;background:var(--stage-bg)" src="${poseUrl}" alt="Contact SAM 3D mesh">` : '<p>No contact pose image saved.</p>'}</div>
        </article>
      </div>
      ${buildNarrativeCards(row, null)}
    </div>`;
    return;
  }

  const frames = telemetry.frames;
  const phases = telemetry.phases?.sample_positions || {};
  const phaseByPos = {};
  Object.entries(phases).forEach(([k, v]) => { phaseByPos[v] = k.slice(0, 4).toUpperCase(); });
  const range = patchRange(frames);
  const maxL = Math.max(...frames.map((f) => f.pose_mhr70?.wrist_speed_l ?? 0), 0);
  const maxR = Math.max(...frames.map((f) => f.pose_mhr70?.wrist_speed_r ?? 0), 0);
  const domArm = maxR >= maxL ? 'r_arm' : 'l_arm';

  const imgCache = frames.map((f) => {
    const img = new Image();
    img.src = apiUrl(f.frame_image);
    const mask = f.mesh_silhouette_mask_png ? new Image() : null;
    if (mask) mask.src = f.mesh_silhouette_mask_png;
    return { img, mask };
  });

  const studio = {
    pos: phases.contact ?? Math.floor(frames.length / 2),
    diffA: phases.preparation ?? 0,
    diffB: phases.contact ?? Math.min(frames.length - 1, 1),
    showSam: true,
    showOthers: true,
    showPose: true,
    showDino: true,
    showCourtLines: Boolean(telemetry.court?.detected),
    splitView: false,
    dinoAlpha: 0.62,
    samAlpha: 0.65,
    timer: null,
  };

  const optionHtml = frames.map((f, i) =>
    `<option value="${i}">#${i} · f${f.frame_number}${phaseByPos[i] ? ` (${phaseByPos[i]})` : ''}</option>`).join('');

  host.innerHTML = `<div class="studio-shell">
    <div class="studio-grid-top">
      <article class="panel">
        <header>
          <div><h2>Multi-Layer Video &amp; CV Canvas</h2><p>Exact sampled frame overlay · SAM 3D Body mesh + MHR70 pose + DINOv3 patch L2 norms</p></div>
          <span class="mono" style="font-size:0.78rem;color:var(--accent)" data-el="frame-badge"></span>
        </header>
        <div class="cv-toolbar">
          <label class="layer-toggle on"><input type="checkbox" data-ctl="showSam" checked> SAM 3D Mesh</label>
          <label class="layer-toggle on"><input type="checkbox" data-ctl="showOthers" checked> Competing Tracks</label>
          <label class="layer-toggle on"><input type="checkbox" data-ctl="showPose" checked> MHR70 Pose</label>
          <label class="layer-toggle on"><input type="checkbox" data-ctl="showDino" checked> DINOv3 Patch Norms</label>
          <label class="layer-toggle${telemetry.court?.detected ? ' on' : ''}"><input type="checkbox" data-ctl="showCourtLines"${telemetry.court?.detected ? ' checked' : ''}> Court Lines</label>
          <label class="layer-toggle"><input type="checkbox" data-ctl="splitView"> Raw | AI Split</label>
          <label class="opacity-control">Heatmap <input type="range" min="0" max="1" step="0.05" value="0.62" data-ctl="dinoAlpha"></label>
        </div>
        <div class="cv-stage-wrap">
          <div class="cv-stage-grid" data-el="stage-grid">
            <div class="cv-pane" data-el="raw-pane" hidden>
              <canvas data-el="raw-canvas"></canvas>
              <span class="cv-pane-tag">RAW SAMPLED FRAME</span>
            </div>
            <div class="cv-pane">
              <canvas data-el="main-canvas"></canvas>
              <span class="cv-pane-tag">AI TELEMETRY OVERLAY</span>
            </div>
          </div>
        </div>
        <div class="cv-hover-info">
          <span data-el="probe">Hover over crop to inspect DINOv3 patch norm · Click frames below to scrub</span>
          <div class="unavail-pills">
            <span class="${telemetry.court?.detected ? 'kv-pill' : 'pill-muted'}">${telemetry.court?.detected ? 'Court lines: Homography locked' : 'Court lines: Unavailable'}</span>
            <span class="pill-muted">Racket mask: Unavailable</span>
            <span class="pill-muted">Ball mask: Unavailable</span>
          </div>
        </div>
      </article>

      <article class="panel">
        <header><div><h2>DINOv3 Feature Explorer</h2><p>Crop patch norms (${escape((frames[0].dino?.grid_hw || [0, 0]).join('×'))}, L${frames[0].dino?.layer ?? '—'}) &amp; CLS cosine matrix</p></div></header>
        <div class="dino-explorer-body">
          <div class="diff-selectors">
            <label>A <select data-el="sel-a">${optionHtml}</select></label>
            <label>B <select data-el="sel-b">${optionHtml}</select></label>
            <button type="button" class="secondary" data-act="preset-pc" style="padding:4px 8px;font-size:0.74rem">Prep vs Contact</button>
            <span class="mono" style="margin-left:auto;color:var(--accent);font-size:0.78rem" data-el="pair-cos"></span>
          </div>
          <div class="diff-pair">
            <div class="diff-card"><canvas data-el="diff-a"></canvas><div class="diff-card-foot" data-el="foot-a"></div></div>
            <div class="diff-card"><canvas data-el="diff-b"></canvas><div class="diff-card-foot" data-el="foot-b"></div></div>
          </div>
          <div class="quadrant-delta" data-el="quads"></div>
          <div class="matrix-wrap">
            <div style="display:flex;justify-content:space-between;align-items:center;font-size:0.78rem">
              <strong>Temporal CLS Cosine Matrix (${frames.length}×${frames.length})</strong>
              <span class="mono" style="color:var(--muted)" data-el="matrix-probe">Click cell to compare A vs B</span>
            </div>
            <canvas class="matrix-canvas" data-el="matrix"></canvas>
          </div>
        </div>
      </article>
    </div>

    <article class="panel">
      <header>
        <div><h2>Interactive Shot Timeline &amp; Kinematics Scrubber</h2><p>Synchronized sampled filmstrip, detected phases &amp; torso-normalized MHR70 wrist velocities</p></div>
        ${videoUrl ? `<a class="secondary" href="${videoUrl}" target="_blank" rel="noopener" style="padding:5px 10px;font-size:0.78rem">Open MP4 stream</a>` : ''}
      </header>
      <div class="timeline-body">
        <div class="scrubber-controls">
          <button type="button" class="secondary" data-act="play" style="padding:6px 12px">Play steps</button>
          <button type="button" class="secondary" data-act="prev-f" style="padding:6px 10px">◀ Prev</button>
          <input type="range" min="0" max="${frames.length - 1}" value="${studio.pos}" data-el="slider" aria-label="Sampled frame index">
          <button type="button" class="secondary" data-act="next-f" style="padding:6px 10px">Next ▶</button>
          <span class="mono" style="font-size:0.78rem;color:var(--muted)" data-el="kin-readout"></span>
        </div>
        <div class="filmstrip" data-el="strip">
          ${frames.map((f, i) => `<button type="button" class="thumb-btn${i === studio.pos ? ' active' : ''}" data-pos="${i}">
            <img src="${apiUrl(f.frame_image)}" alt="Frame ${f.frame_number}">
            <div class="thumb-meta"><span>f${f.frame_number}</span>${phaseByPos[i] ? `<span class="phase-chip">${phaseByPos[i]}</span>` : f.interpolated_box ? '<span style="color:var(--dim)">interp</span>' : ''}</div>
          </button>`).join('')}
        </div>
        <canvas class="curve-canvas" data-el="curve"></canvas>
      </div>
    </article>

    <div class="studio-grid-mid">
      ${buildCourtModule(telemetry, 'Court-line homography could not lock onto visible ITF court lines in this clip.')}
      <article class="panel">
        <header><div><h2>Contact Pose &amp; Vector Artifact</h2><p>Frozen 128D metric projection outputs</p></div></header>
        <div style="padding:16px">
          ${poseUrl ? `<img style="width:100%;max-height:220px;object-fit:contain;background:var(--stage-bg);border:1px solid var(--border);border-radius:8px" src="${poseUrl}" alt="Contact SAM 3D pose">` : '<p>No saved contact JPEG.</p>'}
        </div>
      </article>
    </div>

    ${buildNarrativeCards(row, telemetry)}
  </div>`;

  const q = (name) => host.querySelector(`[data-el="${name}"]`);
  const stopPlay = () => {
    if (studio.timer) { clearInterval(studio.timer); studio.timer = null; }
    const playBtn = host.querySelector('[data-act="play"]');
    if (playBtn) playBtn.textContent = 'Play steps';
  };
  host._stopTimer = stopPlay;

  function drawMainCanvas() {
    const f = frames[studio.pos];
    const { img, mask } = imgCache[studio.pos];
    const vw = telemetry.video.width, vh = telemetry.video.height;
    const rawGrid = q('stage-grid'), rawPane = q('raw-pane');
    rawPane.hidden = !studio.splitView;
    rawGrid.classList.toggle('split', studio.splitView);

    const drawSingle = (canvas, withOverlays) => {
      if (!img.complete || !img.naturalWidth) return;
      canvas.width = vw; canvas.height = vh;
      const ctx = canvas.getContext('2d');
      ctx.clearRect(0, 0, vw, vh);
      ctx.drawImage(img, 0, 0, vw, vh);
      if (!withOverlays) return;

      if (studio.showCourtLines && f.court?.detected && f.court?.lines_px?.length) {
        ctx.save();
        ctx.strokeStyle = 'rgba(250, 204, 21, 0.85)';
        ctx.lineWidth = Math.max(1.2, vw / 480);
        for (const [[lx1, ly1], [lx2, ly2]] of f.court.lines_px) {
          ctx.beginPath(); ctx.moveTo(lx1, ly1); ctx.lineTo(lx2, ly2); ctx.stroke();
        }
        if (f.court.ground_px?.length === 2) {
          const [gx, gy] = f.court.ground_px;
          ctx.fillStyle = '#FACC15';
          ctx.beginPath(); ctx.arc(gx, gy, Math.max(3.5, vw / 180), 0, 2 * Math.PI); ctx.fill();
          ctx.strokeStyle = '#13261C';
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }
        ctx.restore();
      }

      if (studio.showOthers) {
        ctx.save();
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.55)';
        ctx.lineWidth = Math.max(1, vw / 480);
        ctx.setLineDash([5, 4]);
        for (const o of f.other_person_bboxes || []) {
          const [ox1, oy1, ox2, oy2] = o.bbox_xyxy;
          ctx.strokeRect(ox1, oy1, ox2 - ox1, oy2 - oy1);
        }
        ctx.restore();
      }

      if (studio.showDino && f.dino?.patch_l2_norms) {
        const [cx1, cy1, cx2, cy2] = f.dino.crop_bbox_xyxy;
        drawPatchHeatmap(ctx, f.dino.patch_l2_norms, cx1, cy1, cx2 - cx1, cy2 - cy1, range, studio.dinoAlpha);
      }

      if (studio.showSam) {
        if (mask && mask.complete && mask.naturalWidth) {
          ctx.save();
          ctx.globalAlpha = studio.samAlpha;
          ctx.drawImage(mask, 0, 0, vw, vh);
          ctx.restore();
        }
        if (f.mesh_contour_polygons?.length) {
          ctx.save();
          ctx.strokeStyle = '#22D3EE';
          ctx.lineWidth = Math.max(1.5, vw / 360);
          for (const poly of f.mesh_contour_polygons) {
            ctx.beginPath();
            poly.forEach(([px, py], idx) => idx ? ctx.lineTo(px, py) : ctx.moveTo(px, py));
            ctx.closePath();
            ctx.stroke();
          }
          ctx.restore();
        }
        const [bx1, by1, bx2, by2] = f.hitter_bbox_xyxy;
        ctx.save();
        ctx.strokeStyle = f.interpolated_box ? '#FACC15' : '#10B981';
        ctx.lineWidth = Math.max(1.5, vw / 420);
        if (f.interpolated_box) ctx.setLineDash([4, 3]);
        ctx.strokeRect(bx1, by1, bx2 - bx1, by2 - by1);
        ctx.restore();
      }

      if (studio.showPose && f.pose_mhr70?.keypoints_2d) {
        const pts = f.pose_mhr70.keypoints_2d;
        ctx.save();
        ctx.lineCap = 'round';
        for (const [a, b, group] of SKELETON_EDGES) {
          if (!pts[a] || !pts[b]) continue;
          ctx.strokeStyle = group === domArm ? '#FACC15' : group === 'torso' ? '#38BDF8' : '#10B981';
          ctx.lineWidth = group === domArm ? Math.max(2.5, vw / 240) : Math.max(1.8, vw / 320);
          ctx.beginPath(); ctx.moveTo(pts[a][0], pts[a][1]); ctx.lineTo(pts[b][0], pts[b][1]); ctx.stroke();
        }
        for (const [name, [px, py]] of Object.entries(pts)) {
          ctx.fillStyle = name.includes('wrist') ? '#FACC15' : '#F8FAFC';
          ctx.beginPath(); ctx.arc(px, py, Math.max(2.5, vw / 220), 0, 2 * Math.PI); ctx.fill();
        }
        ctx.restore();
      }
    };

    drawSingle(q('main-canvas'), true);
    if (studio.splitView) drawSingle(q('raw-canvas'), false);
    const phaseTag = phaseByPos[studio.pos] ? ` · ${phaseByPos[studio.pos]}` : '';
    q('frame-badge').textContent = `#${studio.pos + 1}/${frames.length} · f${f.frame_number} (${fixed(f.time_sec, 2)}s)${phaseTag}`;
    q('kin-readout').textContent = `L-Wrist: ${fixed(f.pose_mhr70?.wrist_speed_l, 2)} · R-Wrist: ${fixed(f.pose_mhr70?.wrist_speed_r, 2)} · Twist cos: ${fixed(f.pose_mhr70?.torso_twist_cos, 2)} · Mesh cov: ${(100 * (f.hitter_mesh_coverage_ratio || 0)).toFixed(2)}%`;
  }

  function drawDiff() {
    q('sel-a').value = String(studio.diffA);
    q('sel-b').value = String(studio.diffB);
    const drawCrop = (idx, canvasEl, footEl) => {
      const f = frames[idx];
      const { img } = imgCache[idx];
      const [cx1, cy1, cx2, cy2] = f.dino.crop_bbox_xyxy;
      const cw = Math.max(1, cx2 - cx1), ch = Math.max(1, cy2 - cy1);
      canvasEl.width = 224; canvasEl.height = 224;
      const ctx = canvasEl.getContext('2d');
      ctx.fillStyle = '#05080F'; ctx.fillRect(0, 0, 224, 224);
      if (img.complete && img.naturalWidth) ctx.drawImage(img, cx1, cy1, cw, ch, 0, 0, 224, 224);
      drawPatchHeatmap(ctx, f.dino.patch_l2_norms, 0, 0, 224, 224, range, 0.58);
      footEl.innerHTML = `<span>f${f.frame_number}${phaseByPos[idx] ? ` (${phaseByPos[idx]})` : ''}</span><span>crop ${cw}×${ch}</span>`;
    };
    drawCrop(studio.diffA, q('diff-a'), q('foot-a'));
    drawCrop(studio.diffB, q('diff-b'), q('foot-b'));

    const sim = telemetry.dinov3_similarity?.matrix?.[studio.diffA]?.[studio.diffB];
    q('pair-cos').textContent = `CLS cos(A, B) = ${fixed(sim, 4)}`;

    const qA = frames[studio.diffA].dino?.pooled_2x2_norms || [[0, 0], [0, 0]];
    const qB = frames[studio.diffB].dino?.pooled_2x2_norms || [[0, 0], [0, 0]];
    const labels = [['Upper-L', qA[0][0], qB[0][0]], ['Upper-R', qA[0][1], qB[0][1]],
      ['Lower-L', qA[1][0], qB[1][0]], ['Lower-R', qA[1][1], qB[1][1]]];
    q('quads').innerHTML = labels.map(([name, va, vb]) => {
      const d = vb - va;
      return `<div class="quad-item"><span>${name} (2×2 Δ)</span><strong style="color:${d >= 0 ? 'var(--accent)' : 'var(--bad)'}">${d >= 0 ? '+' : ''}${d.toFixed(2)}</strong></div>`;
    }).join('');
  }

  function drawMatrix() {
    const m = telemetry.dinov3_similarity?.matrix;
    if (!m?.length) return;
    const n = m.length;
    const canvas = q('matrix');
    const size = 280;
    canvas.width = size; canvas.height = size;
    const ctx = canvas.getContext('2d');
    const pad = 24, cell = (size - pad - 6) / n;
    ctx.clearRect(0, 0, size, size);
    ctx.font = '9px ui-monospace, monospace';
    ctx.fillStyle = '#4A5E52';
    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        const t = Math.max(0, Math.min(1, (m[r][c] - 0.5) / 0.5));
        const [rr, gg, bb] = heatmapColor(t);
        ctx.fillStyle = `rgb(${rr},${gg},${bb})`;
        ctx.fillRect(pad + c * cell, pad + r * cell, cell - 0.5, cell - 0.5);
      }
      if (phaseByPos[r]) {
        ctx.fillStyle = '#54008B';
        ctx.fillText(phaseByPos[r][0], pad + r * cell + cell * 0.25, 16);
        ctx.fillText(phaseByPos[r][0], 6, pad + r * cell + cell * 0.7);
      }
    }
    ctx.strokeStyle = '#13261C';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(pad + studio.diffB * cell, pad + studio.diffA * cell, cell, cell);
    ctx.strokeStyle = '#006633';
    ctx.strokeRect(pad + studio.pos * cell, pad + studio.pos * cell, cell, cell);
  }

  function drawCurve() {
    const canvas = q('curve');
    const w = canvas.clientWidth || 720, h = 140;
    canvas.width = w; canvas.height = h;
    const ctx = canvas.getContext('2d');
    const n = frames.length;
    const padL = 36, padR = 14, padT = 18, padB = 22;
    const pw = w - padL - padR, ph = h - padT - padB;
    const xOf = (i) => padL + (n > 1 ? (i / (n - 1)) * pw : pw / 2);

    const ls = frames.map((f) => f.pose_mhr70?.wrist_speed_l ?? 0);
    const rs = frames.map((f) => f.pose_mhr70?.wrist_speed_r ?? 0);
    const maxS = Math.max(1, ...ls, ...rs);
    const yOf = (v) => padT + ph * (1 - v / maxS);

    ctx.strokeStyle = 'rgba(19, 38, 28, 0.16)';
    ctx.beginPath(); ctx.moveTo(padL, padT); ctx.lineTo(padL, h - padB); ctx.lineTo(w - padR, h - padB); ctx.stroke();

    Object.entries(phases).forEach(([name, idx]) => {
      const x = xOf(idx);
      ctx.save();
      ctx.strokeStyle = name === 'contact' ? 'rgba(84, 0, 139, 0.65)' : 'rgba(74, 94, 82, 0.35)';
      ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, h - padB); ctx.stroke();
      ctx.fillStyle = name === 'contact' ? '#54008B' : '#4A5E52';
      ctx.font = '10px ui-monospace, monospace';
      ctx.fillText(name.slice(0, 4).toUpperCase(), Math.min(w - 38, Math.max(padL, x - 12)), 12);
      ctx.restore();
    });

    const plotSeries = (arr, color) => {
      ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath();
      arr.forEach((v, i) => i ? ctx.lineTo(xOf(i), yOf(v)) : ctx.moveTo(xOf(i), yOf(v)));
      ctx.stroke(); ctx.restore();
    };
    plotSeries(ls, '#0284C7');
    plotSeries(rs, '#54008B');

    const cx = xOf(studio.pos);
    ctx.strokeStyle = '#006633'; ctx.lineWidth = 1.8;
    ctx.beginPath(); ctx.moveTo(cx, padT); ctx.lineTo(cx, h - padB); ctx.stroke();

    ctx.font = '10px ui-monospace, monospace';
    ctx.fillStyle = '#0284C7'; ctx.fillText('L-wrist', padL + 6, h - 6);
    ctx.fillStyle = '#54008B'; ctx.fillText('R-wrist', padL + 64, h - 6);
    ctx.fillStyle = '#4A5E52'; ctx.fillText(`Peak ${maxS.toFixed(1)} torso/s`, w - 125, h - 6);
  }

  let courtHits = [];
  function drawCourtView() {
    const canvas = q('court-canvas');
    if (!canvas || !telemetry.court?.detected) return;
    const w = 420, h = 680;
    canvas.width = w; canvas.height = h;
    const ctx = canvas.getContext('2d');
    const scale = Math.min((w - 36) / 16.97, (h - 36) / 31.77);
    const ox = (w - 10.97 * scale) / 2;
    const oy = (h - 23.77 * scale) / 2;
    const tx = (xm) => ox + xm * scale;
    const ty = (ym) => oy + ym * scale;

    // Wimbledon grass outer apron and inner playing turf.
    ctx.fillStyle = '#235C36';
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = '#2E7445';
    ctx.fillRect(tx(0), ty(0), 10.97 * scale, 23.77 * scale);
    ctx.fillStyle = 'rgba(255,255,255,0.035)';
    for (let band = 0; band < 12; band += 2) {
      const y0 = (23.77 / 12) * band;
      ctx.fillRect(tx(0), ty(y0), 10.97 * scale, (23.77 / 12) * scale);
    }

    // Standard ITF lines in meters.
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.9)';
    ctx.lineWidth = 2;
    const drawLineM = (x1, y1, x2, y2) => {
      ctx.beginPath(); ctx.moveTo(tx(x1), ty(y1)); ctx.lineTo(tx(x2), ty(y2)); ctx.stroke();
    };
    drawLineM(0, 0, 10.97, 0);
    drawLineM(0, 23.77, 10.97, 23.77);
    drawLineM(0, 0, 0, 23.77);
    drawLineM(10.97, 0, 10.97, 23.77);
    drawLineM(1.37, 0, 1.37, 23.77);
    drawLineM(9.60, 0, 9.60, 23.77);
    drawLineM(1.37, 5.485, 9.60, 5.485);
    drawLineM(1.37, 18.285, 9.60, 18.285);
    drawLineM(5.485, 5.485, 5.485, 18.285);

    // Net line across the middle in Wimbledon purple/white accent.
    ctx.strokeStyle = '#E9D5FF';
    ctx.lineWidth = 3;
    drawLineM(-0.6, 11.885, 11.57, 11.885);

    // Other detected in-court players on the active frame.
    const curFrame = frames[studio.pos];
    for (const op of curFrame?.court?.other_players_m || []) {
      const px = Math.min(w - 8, Math.max(8, tx(op[0])));
      const py = Math.min(h - 8, Math.max(8, ty(op[1])));
      ctx.fillStyle = 'rgba(226, 232, 240, 0.85)';
      ctx.strokeStyle = '#1E293B';
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(px, py, 5, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
    }

    // Hitter trajectory path & clickable sampled nodes.
    courtHits = [];
    const pathPts = [];
    frames.forEach((f, idx) => {
      const hm = f.court?.hitter_m;
      if (!hm) return;
      const px = Math.min(w - 10, Math.max(10, tx(hm[0])));
      const py = Math.min(h - 10, Math.max(10, ty(hm[1])));
      pathPts.push({ idx, px, py, hm, source: f.court.source });
      courtHits.push({ idx, px, py });
    });

    if (pathPts.length > 1) {
      ctx.strokeStyle = 'rgba(250, 204, 21, 0.72)';
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      pathPts.forEach((p, i) => i ? ctx.lineTo(p.px, p.py) : ctx.moveTo(p.px, p.py));
      ctx.stroke();
    }

    pathPts.forEach((p) => {
      const isActive = p.idx === studio.pos;
      const isPhase = Boolean(phaseByPos[p.idx]);
      ctx.fillStyle = isActive ? '#54008B' : p.idx === phases.contact ? '#DC2626' : '#FACC15';
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = isActive ? 2.5 : 1.5;
      ctx.beginPath();
      ctx.arc(p.px, p.py, isActive ? 7.5 : isPhase ? 5.5 : 4, 0, 2 * Math.PI);
      ctx.fill();
      ctx.stroke();
      if (isPhase) {
        ctx.fillStyle = '#FFFFFF';
        ctx.font = 'bold 10px ui-monospace, monospace';
        ctx.fillText(phaseByPos[p.idx], Math.min(w - 36, p.px + 9), Math.max(14, p.py + 3));
      }
    });

    const probe = q('court-probe');
    if (probe) {
      const hm = curFrame?.court?.hitter_m;
      probe.textContent = hm
        ? `f${curFrame.frame_number}: (${hm[0].toFixed(2)}m, ${hm[1].toFixed(2)}m) · ${curFrame.court.source} · Ball tracking: Unavailable`
        : `f${curFrame.frame_number}: Court position unavailable`;
    }
  }

  function syncAll() {
    q('slider').value = String(studio.pos);
    host.querySelectorAll('.thumb-btn').forEach((btn, i) => btn.classList.toggle('active', i === studio.pos));
    drawMainCanvas();
    drawDiff();
    drawMatrix();
    drawCurve();
    drawCourtView();
  }

  imgCache.forEach(({ img, mask }) => {
    img.onload = () => { drawMainCanvas(); drawDiff(); };
    if (mask) mask.onload = () => { drawMainCanvas(); };
  });

  host.querySelectorAll('[data-ctl]').forEach((input) => {
    input.addEventListener('input', () => {
      const key = input.dataset.ctl;
      if (input.type === 'checkbox') {
        studio[key] = input.checked;
        input.closest('.layer-toggle')?.classList.toggle('on', input.checked);
      } else {
        studio[key] = Number(input.value);
      }
      drawMainCanvas();
    });
  });

  q('slider').addEventListener('input', (e) => { studio.pos = Number(e.target.value); syncAll(); });
  host.querySelector('[data-el="strip"]').addEventListener('click', (e) => {
    const btn = e.target.closest('[data-pos]');
    if (btn) { studio.pos = Number(btn.dataset.pos); syncAll(); }
  });
  host.querySelector('[data-act="prev-f"]').addEventListener('click', () => {
    studio.pos = (studio.pos - 1 + frames.length) % frames.length; syncAll();
  });
  host.querySelector('[data-act="next-f"]').addEventListener('click', () => {
    studio.pos = (studio.pos + 1) % frames.length; syncAll();
  });
  host.querySelector('[data-act="play"]').addEventListener('click', (e) => {
    if (studio.timer) { stopPlay(); return; }
    e.target.textContent = 'Pause';
    studio.timer = setInterval(() => { studio.pos = (studio.pos + 1) % frames.length; syncAll(); }, 280);
  });

  q('sel-a').addEventListener('change', (e) => { studio.diffA = Number(e.target.value); drawDiff(); drawMatrix(); });
  q('sel-b').addEventListener('change', (e) => { studio.diffB = Number(e.target.value); drawDiff(); drawMatrix(); });
  host.querySelector('[data-act="preset-pc"]').addEventListener('click', () => {
    studio.diffA = phases.preparation ?? 0;
    studio.diffB = phases.contact ?? Math.min(frames.length - 1, 1);
    drawDiff(); drawMatrix();
  });

  q('matrix').addEventListener('click', (e) => {
    const rect = e.target.getBoundingClientRect();
    const n = frames.length, pad = 24, size = 280;
    const mx = ((e.clientX - rect.left) / rect.width) * size - pad;
    const my = ((e.clientY - rect.top) / rect.height) * size - pad;
    const cell = (size - pad - 6) / n;
    const c = Math.floor(mx / cell), r = Math.floor(my / cell);
    if (r >= 0 && r < n && c >= 0 && c < n) {
      studio.diffA = r; studio.diffB = c; studio.pos = r; syncAll();
    }
  });
  q('matrix').addEventListener('mousemove', (e) => {
    const rect = e.target.getBoundingClientRect();
    const n = frames.length, pad = 24, size = 280;
    const cell = (size - pad - 6) / n;
    const c = Math.floor((((e.clientX - rect.left) / rect.width) * size - pad) / cell);
    const r = Math.floor((((e.clientY - rect.top) / rect.height) * size - pad) / cell);
    if (r >= 0 && r < n && c >= 0 && c < n) {
      const sim = telemetry.dinov3_similarity.matrix[r][c];
      q('matrix-probe').textContent = `f${frames[r].frame_number} vs f${frames[c].frame_number}: cos = ${fixed(sim, 4)}`;
    }
  });

  q('main-canvas').addEventListener('mousemove', (e) => {
    const f = frames[studio.pos];
    if (!f.dino?.patch_l2_norms) return;
    const rect = e.target.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * telemetry.video.width;
    const y = ((e.clientY - rect.top) / rect.height) * telemetry.video.height;
    const [cx1, cy1, cx2, cy2] = f.dino.crop_bbox_xyxy;
    if (x >= cx1 && x <= cx2 && y >= cy1 && y <= cy2) {
      const norms = f.dino.patch_l2_norms;
      const r = Math.min(norms.length - 1, Math.max(0, Math.floor(((y - cy1) / (cy2 - cy1)) * norms.length)));
      const c = Math.min(norms[0].length - 1, Math.max(0, Math.floor(((x - cx1) / (cx2 - cx1)) * norms[0].length)));
      q('probe').textContent = `DINOv3 patch [${r}, ${c}] L2 norm = ${norms[r][c].toFixed(3)} at (${Math.round(x)}, ${Math.round(y)})px`;
    } else {
      q('probe').textContent = `Pixel (${Math.round(x)}, ${Math.round(y)})px · outside DINOv3 hitter crop`;
    }
  });

  q('court-canvas')?.addEventListener('click', (e) => {
    if (!courtHits.length) return;
    const rect = e.target.getBoundingClientRect();
    const cx = ((e.clientX - rect.left) / rect.width) * 420;
    const cy = ((e.clientY - rect.top) / rect.height) * 680;
    let best = null, bestD = 24 * 24;
    for (const pt of courtHits) {
      const d = (pt.px - cx) ** 2 + (pt.py - cy) ** 2;
      if (d < bestD) { bestD = d; best = pt.idx; }
    }
    if (best !== null) { studio.pos = best; syncAll(); }
  });

  syncAll();
}

/* ---------------- Jobs, Uploads & Navigation ---------------- */

const jobHeaders = { 'X-Dashboard-Request': '1' };
let singleLive = false;
let uploadCatalog = [];

function showAnalysis(id, name, analysis, panel = 'live') {
  $(`${panel}-analysis`).hidden = false;
  $(`${panel}-clip`).textContent = name || 'Uploaded clip';
  $(`${panel}-stage`).textContent = analysis?.stage || 'Preparing clip and loading models…';
  const progress = $(`${panel}-progress`);
  progress.hidden = !analysis?.total;
  if (analysis?.total) { progress.max = analysis.total; progress.value = analysis.completed; }
  $(`${panel}-frame`).textContent = analysis?.total ? `${analysis.completed} of ${analysis.total} sampled frames processed` : '';
  const img = $(`${panel}-image`);
  img.hidden = !analysis?.image;
  if (analysis?.image) {
    const url = apiUrl(`/api/jobs/${id}/${analysis.image}?frame=${analysis.frame}&clip=${encodeURIComponent(name || '')}`);
    if (img.getAttribute('src') !== url) img.src = url;
  }
}

async function trackJob(id, messageId) {
  const url = `/api/jobs/${id}`;
  for (;;) {
    const data = await request(url);
    if (data.kind === 'batch' && data.status === 'running') showAnalysis(id, data.progress?.current_clip, data.analysis, 'batch');
    if (data.kind === 'placement' && data.status === 'running') showAnalysis(id, data.name, data.analysis);
    if (data.status === 'complete') return data;
    if (data.status === 'failed') {
      const error = new Error(data.error);
      error.log = apiUrl(`${url}/console.log`);
      throw error;
    }
    showMessage(messageId, data.progress ? `Processed ${data.progress.completed} of ${data.progress.total} clips.`
      : data.kind === 'batch' ? 'Loading SAM 3D Body + DINOv3 and test set…' : 'Analyzing clip on GPU & exporting telemetry…');
    await new Promise((resolve) => setTimeout(resolve, 1500));
  }
}

function jobError(id, error) {
  showMessage(id, error.message, true);
  if (error.log) {
    const link = document.createElement('a');
    link.href = apiUrl(error.log); link.textContent = 'Run log'; link.target = '_blank'; link.rel = 'noopener';
    $(id).append(link);
  }
}

function renderPlacement(id, row, name, analysis, clipId, telemetryUrl = null) {
  const path = apiUrl(`/api/jobs/${id}`);
  const original = state.clips.find((clip) => clip.clip_id === clipId);
  const pose = analysis?.image === 'contact.jpg' ? `${path}/contact.jpg` : (original?.pose ? apiUrl(original.pose) : null);
  const resolvedTelemetryUrl = telemetryUrl ? apiUrl(telemetryUrl) : null;
  $('placement-result').innerHTML = `<h2>Placement result</h2><div class="clip-title">${escape(name)}</div>${badge(row)}
    <video class="frame" controls playsinline preload="none" ${pose ? `poster="${pose}"` : ''} src="${path}/playback"></video>
    <div class="detail-links">
      ${pose ? `<a href="${pose}" target="_blank" rel="noopener">${analysis?.image === 'contact.jpg' ? 'SAM contact overlay' : 'Earlier evaluation overlay'}</a>` : ''}
      <a href="${path}/input.mp4" download="${escape(name)}">Save original video</a>
      ${resolvedTelemetryUrl ? `<a href="${resolvedTelemetryUrl}" download="telemetry.json">Download telemetry JSON</a>` : ''}
    </div>
    ${row.status === 'ok' ? `${scores(row)}<a href="${path}/placement.png" target="_blank" rel="noopener"><img class="result-map" src="${path}/placement.png" alt="UMAP map marking this clip"></a>` : `<p>${escape(row.error)}</p>`}`;
  mountStudio($('place-studio'), {
    row,
    telemetryUrl: resolvedTelemetryUrl,
    videoUrl: `${path}/playback`,
    poseUrl: pose || null,
  });
}

async function drawUploads() {
  try {
    uploadCatalog = await request('/api/uploads');
    filterUploads();
    linkSavedAnalysis();
  } catch (error) {
    $('uploads').textContent = error.message;
  }
}

function filterUploads() {
  const term = $('upload-search').value.toLowerCase().trim();
  const uploads = uploadCatalog.filter((job) => `${job.clip_id || ''} ${job.name || ''} ${job.region || ''}`.toLowerCase().includes(term));
  $('upload-count').textContent = `${uploads.length} of ${uploadCatalog.length} saved uploads`;
  $('uploads').innerHTML = uploads.map((job) => `<tr><td><a class="clip-button" href="#placement/${job.id}">${escape(job.name || 'Uploaded clip')}</a></td>
    <td>${job.region ? badge({ region: job.region }) : job.status === 'running' ? 'Analyzing' : 'Run failed'}</td></tr>`).join('') ||
    '<tr><td colspan="2">No matching uploads.</td></tr>';
}

function linkSavedAnalysis() {
  const link = $('saved-analysis');
  if (!link) return;
  const row = state.clips[state.selected];
  const saved = uploadCatalog.find((job) => job.clip_id === row.clip_id && job.status === 'complete');
  link.hidden = !saved;
  if (saved) link.href = `#placement/${saved.id}`;
}

$('upload-search').addEventListener('input', filterUploads);

function chooseFile(file) {
  if (!file) return;
  if (!/\.mp4$/i.test(file.name) || file.size > 200 * 1024 ** 2 || !file.size) {
    state.file = null;
    if (state.preview) URL.revokeObjectURL(state.preview);
    state.preview = null;
    $('file').value = '';
    $('preview').removeAttribute('src');
    $('preview').load();
    $('preview').hidden = true;
    $('filename').textContent = 'Choose an MP4';
    $('submit').disabled = true;
    showMessage('job-status', 'Choose a nonempty MP4 up to 200 MiB.', true);
    return;
  }
  state.file = file;
  if (state.preview) URL.revokeObjectURL(state.preview);
  state.preview = URL.createObjectURL(file);
  $('preview').src = state.preview;
  $('preview').hidden = false;
  $('filename').textContent = file.name;
  $('submit').disabled = false;
  showMessage('job-status', '');
}

function showPage(button) {
  document.querySelectorAll('.nav').forEach((item) => {
    item.classList.toggle('active', item === button);
    if (item === button) item.setAttribute('aria-current', 'page'); else item.removeAttribute('aria-current');
  });
  document.querySelectorAll('.page').forEach((section) => { section.hidden = section.id !== button.dataset.page; });
  $('breadcrumb').textContent = button.textContent.trim().replace(/^[▦⊕]\s*/, '');
  drawMap(); window.scrollTo(0, 0);
}
document.querySelectorAll('.nav').forEach((button) => button.addEventListener('click', () => {
  location.hash = button.dataset.page;
}));
$('rows').addEventListener('click', (event) => {
  const button = event.target.closest('[data-index]');
  if (button) { selectClip(Number(button.dataset.index)); $('eval-studio').scrollIntoView({ block: 'nearest' }); }
});
$('search').addEventListener('input', () => { state.page = 0; drawRows(); drawMap(); });
$('filter').addEventListener('change', () => { state.page = 0; drawRows(); drawMap(); });
$('prev').addEventListener('click', () => { state.page--; drawRows(); });
$('next').addEventListener('click', () => { state.page++; drawRows(); });
$('map').addEventListener('click', ({ offsetX, offsetY }) => {
  const ranked = state.dots.map((dot) => ({ ...dot, distance: Math.hypot(offsetX - dot.x, offsetY - dot.y) }));
  const closest = ranked.sort((a, b) => a.distance - b.distance)[0];
  if (closest?.distance <= 12) selectClip(closest.index);
});
new ResizeObserver(drawMap).observe($('plot'));
$('file').addEventListener('change', (event) => chooseFile(event.target.files[0]));
$('preview').addEventListener('error', () => {
  if (state.file && !singleLive && $('preview').getAttribute('src') === state.preview) {
    $('preview').hidden = true;
    showMessage('job-status', 'This codec needs a playback copy. Select Analyze clip to process the original video.');
  }
});
$('drop').addEventListener('dragover', (event) => { event.preventDefault(); $('drop').classList.add('drag'); });
$('drop').addEventListener('dragleave', () => $('drop').classList.remove('drag'));
$('drop').addEventListener('drop', (event) => {
  event.preventDefault(); $('drop').classList.remove('drag');
  if (!$('file').disabled) chooseFile(event.dataTransfer.files[0]);
});
$('upload').addEventListener('submit', async (event) => {
  event.preventDefault();
  if (!state.file) return;
  singleLive = true;
  $('submit').disabled = true; $('file').disabled = true;
  $('placement-result').innerHTML = '<h2>Placement result</h2><p>Analysis in progress.</p>';
  showMessage('job-status', runtime.mode === 'cloud' ? 'Uploading clip to Cloud GPU worker…' : 'Saving the clip on this computer…');
  try {
    const { id } = await request('/api/place', { method: 'POST', headers: { ...jobHeaders, 'Content-Type': 'video/mp4',
      'X-Clip-Name': encodeURIComponent(state.file.name) }, body: state.file });
    const job = await trackJob(id, 'job-status');
    renderPlacement(id, job.result, state.file.name, job.analysis, job.clip_id, job.telemetry || null);
    history.replaceState(null, '', `#placement/${id}`);
    showMessage('job-status', job.result.status === 'ok' ? 'Placement & telemetry saved.' : 'Analysis completed without a placement.');
  } catch (error) {
    $('placement-result').innerHTML = '<h2>Placement result</h2><p>No result was saved for this attempt.</p>';
    jobError('job-status', error);
  } finally { singleLive = false; $('live-analysis').hidden = true; $('submit').disabled = false; $('file').disabled = false; drawUploads(); }
});
$('batch').addEventListener('click', async () => {
  $('batch').disabled = true;
  showMessage('batch-status', 'Starting the evaluation…');
  try {
    const { id } = await request('/api/batch', { method: 'POST', headers: jobHeaders });
    const job = await trackJob(id, 'batch-status');
    renderEvaluation(job.result, id);
    showMessage('batch-status', 'Test set completed. Showing the new results and frame telemetry.');
  } catch (error) {
    if (Number.isInteger(error.missingVideos)) setMissingVideos(error.missingVideos);
    jobError('batch-status', error);
  } finally {
    $('batch').disabled = Boolean(state.missingVideos);
    $('batch-analysis').hidden = true;
  }
});

async function openUploadLink() {
  const match = window.location.hash.match(/^#placement(?:\/([a-f0-9]{32}))?$/);
  showPage(document.querySelector(match ? '[data-page="placement"]' : '[data-page="evaluation"]'));
  if (!match || !match[1]) return;
  $('placement-result').innerHTML = '<h2>Placement result</h2><p>Loading saved analysis…</p>';
  showMessage('job-status', '');
  try {
    let job = await request(`/api/jobs/${match[1]}`);
    while (job.status === 'running' && window.location.hash === match[0] && !$('placement').hidden) {
      showAnalysis(match[1], job.name, job.analysis);
      await new Promise((resolve) => setTimeout(resolve, 1500));
      job = await request(`/api/jobs/${match[1]}`);
    }
    if (window.location.hash !== match[0] || $('placement').hidden) return;
    $('live-analysis').hidden = true;
    if (job.status === 'complete') {
      renderPlacement(match[1], job.result, job.name || 'Uploaded clip', job.analysis, job.clip_id, job.telemetry || null);
    } else {
      $('placement-result').innerHTML = '<h2>Placement result</h2><p>This run failed before a result could be saved.</p>';
      jobError('job-status', Object.assign(new Error(job.error), { log: `/api/jobs/${match[1]}/console.log` }));
    }
  } catch (error) {
    if (window.location.hash !== match[0]) return;
    $('placement-result').innerHTML = '<h2>Placement result</h2><p>The saved result could not be opened.</p>';
    jobError('job-status', error);
  }
}

window.addEventListener('hashchange', openUploadLink);
loadRuntime().finally(() => {
  drawUploads();
  request('/api/evaluation').then((report) => renderEvaluation(report)).catch((error) => jobError('batch-status', error)).finally(openUploadLink);
  followHeldOut();
});

async function followHeldOut() {
  let delay = 10000;
  try {
    if ($('placement').hidden || document.hidden) return;
    const pointer = await request('/api/held-out-uploads');
    if (!pointer.id) return;
    const job = await request(`/api/jobs/${pointer.id}`);
    const p = job.progress;
    if (job.status === 'failed') { showMessage('heldout-progress', job.error, true); return; }
    if (!p) return;
    const message = `Held-out uploads · ${p.completed} of ${p.total} processed`;
    if ($('heldout-progress').textContent !== message) { showMessage('heldout-progress', message); await drawUploads(); }
    if (job.status === 'running' && p.active_id && !singleLive) {
      delay = 1500;
      const active = await request(`/api/jobs/${p.active_id}`);
      showAnalysis(p.active_id, p.current_clip, active.analysis);
    } else if (!singleLive) $('live-analysis').hidden = true;
    if (job.status === 'running') { setTimeout(followHeldOut, delay); return; }
  } catch (_) {}
  setTimeout(followHeldOut, delay);
}
document.addEventListener?.('visibilitychange', () => { if (!document.hidden) followHeldOut(); });
