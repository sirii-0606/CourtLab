const $ = (id) => document.getElementById(id);
const regions = {
  GOOD_SHOT: { name: 'Good shot', style: 'good', color: '#207b61' },
  NOT_GOOD_SHOT: { name: 'Not good shot', style: 'bad', color: '#b25331' },
  OUT_OF_DISTRIBUTION: { name: 'Out of distribution', style: 'ood', color: '#735495' },
  extraction_failure: { name: 'No placement', style: 'none', color: '#52605a' },
};
const state = { clips: [], selected: 0, page: 0, batch: null, dots: [], file: null, preview: null };
const PAGE_SIZE = 10;
const region = (row) => regions[row.region || row.status];
const fixed = (value, digits = 2) => Number.isFinite(value) ? value.toFixed(digits) : '—';
const percent = (value) => Number.isFinite(value) ? `${(100 * value).toFixed(1)}%` : '—';
const coords = (row) => row.umap_coordinates?.map((value) => fixed(value)).join(', ') ?? '—';
const escape = (value) => String(value ?? '').replace(/[&<>"']/g, (char) => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
})[char]);

async function request(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error ?? 'Request failed.');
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
    <details class="neighbors"><summary>Scoring details</summary><p>The model calls a shot not good at ${percent(row.not_good_probability_threshold)} or above, within the OOD cutoff. Centroid cosine similarities are ${fixed(row.centroid_cosine_similarities?.good, 3)} for good and ${fixed(row.centroid_cosine_similarities?.not_good, 3)} for not good. The quality decision uses the 128-dimensional embedding. The 2D view is approximate and can shift on a repeat run.</p></details>
    <details class="neighbors"><summary>Nearest reference clips (${row.neighbors.length})</summary><ol>${neighbors}</ol></details>`;
}

function plotLink(row) {
  return state.batch ? `/api/jobs/${state.batch}/plots/${String(row.index).padStart(6, '0')}.png`
    : `/media/${row.index}/plot`;
}

function drawDetail() {
  const row = state.clips[state.selected];
  if (!row) return;
  const playable = row.video
    ? `<video class="frame" controls playsinline preload="none" src="/media/${row.index}/playback"${row.pose ? ` poster="${row.pose}"` : ''}></video>`
    : '<p>The video file is unavailable in this checkout. The archived scores are shown below.</p>';
  $('detail').innerHTML = `<h2>Clip ${row.index + 1} of ${state.clips.length}</h2>
    <div class="clip-title">${escape(row.clip_id)}</div>${badge(row)}${playable}
    <div class="detail-links">${row.video ? `<a href="${row.video}" download="${escape(row.clip_id)}.mp4">Save video</a>` : ''}
    ${row.status === 'ok' ? `<a href="${plotLink(row)}" target="_blank" rel="noopener">Individual plot</a>` : ''}
    ${row.pose ? `<a href="${row.pose}" target="_blank" rel="noopener">Hitter overlay</a>` : ''}
    <a id="saved-analysis" hidden>Saved analysis</a></div>
    ${row.status === 'ok' ? scores(row) : `<p>${escape(row.error)}</p>`}`;
  linkSavedAnalysis();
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
     <td>${badge(row)}</td><td>${coords(row)}</td></tr>`).join('') || '<tr><td colspan="4">No clips match the current filters.</td></tr>';
}

function drawMap() {
  const canvas = $('map');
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
  ctx.font = '12px Segoe UI, sans-serif';
  ctx.fillStyle = '#54655b'; ctx.strokeStyle = '#dce6dc';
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
    ctx.globalAlpha = visible ? .83 : .13;
    ctx.fillStyle = region(row).color;
    ctx.beginPath(); ctx.arc(x, y, selected ? 6 : 3.7, 0, 2 * Math.PI); ctx.fill();
    if (selected) { ctx.strokeStyle = '#152e24'; ctx.lineWidth = 1.5; ctx.stroke(); }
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
  if (report.test_manifest) manifest.href = report.test_manifest;
  const download = $('download-report');
  download.href = batch ? `/api/jobs/${batch}/evaluation.json` : '/downloads/evaluation.json';
  download.hidden = false;
  const groups = new Set(state.clips.map((row) => row.group)).size;
  const available = state.clips.filter((row) => row.video).length;
  const missing = state.clips.length - available;
  $('test-set-summary').textContent = `${state.clips.length} held-out videos across ${groups} recording groups. ${available} available for playback.`;
  $('batch').disabled = Boolean(missing);
  $('rerun-help').hidden = !missing;
  $('rerun-help').textContent = missing ? `Restore the ${missing} missing videos to rerun the full set.` : '';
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

const jobHeaders = { 'X-Dashboard-Request': '1' };
let singleLive = false;
let uploadCatalog = [];

function showAnalysis(id, name, analysis, panel = 'live') {
  $(`${panel}-analysis`).hidden = false;
  $(`${panel}-clip`).textContent = name || 'Uploaded clip';
  $(`${panel}-stage`).textContent = analysis?.stage || 'Preparing the clip and loading the model…';
  const progress = $(`${panel}-progress`);
  progress.hidden = !analysis?.total;
  if (analysis?.total) { progress.max = analysis.total; progress.value = analysis.completed; }
  $(`${panel}-frame`).textContent = analysis?.total ? `${analysis.completed} of ${analysis.total} sampled frames processed` : '';
  const img = $(`${panel}-image`);
  img.hidden = !analysis?.image;
  if (analysis?.image) {
    const url = `/api/jobs/${id}/${analysis.image}?frame=${analysis.frame}&clip=${encodeURIComponent(name || '')}`;
    if (img.getAttribute('src') !== url) img.src = url;
  }
}

async function trackJob(id, messageId) {
  const url = `/api/jobs/${id}`;
  for (;;) {
    const data = await request(url);
    if (data.kind === 'batch' && data.status === 'running') showAnalysis(id, data.progress?.current_clip, data.analysis, 'batch');
    if (data.kind === 'placement' && data.status === 'running') showAnalysis(id, data.name, data.analysis);
    if (data.status === 'complete') return data.result;
    if (data.status === 'failed') {
      const error = new Error(data.error);
      error.log = `${url}/console.log`;
      throw error;
    }
    showMessage(messageId, data.progress ? `Processed ${data.progress.completed} of ${data.progress.total} clips.`
      : data.kind === 'batch' ? 'Loading the model and test set…' : 'Analyzing the clip on the GPU…');
    await new Promise((resolve) => setTimeout(resolve, 1500));
  }
}

function jobError(id, error) {
  showMessage(id, error.message, true);
  if (error.log) {
    const link = document.createElement('a');
    link.href = error.log; link.textContent = 'Run log'; link.target = '_blank'; link.rel = 'noopener';
    $(id).append(link);
  }
}

function renderPlacement(id, row, name, analysis, clipId) {
  const path = `/api/jobs/${id}`;
  const original = state.clips.find((clip) => clip.clip_id === clipId);
  const pose = analysis?.image === 'contact.jpg' ? `${path}/contact.jpg` : original?.pose;
  $('placement-result').innerHTML = `<h2>Placement result</h2><div class="clip-title">${escape(name)}</div>${badge(row)}
    <video class="frame" controls playsinline preload="none" ${pose ? `poster="${pose}"` : ''} src="${path}/playback"></video>
    ${pose ? `<a href="${pose}" target="_blank" rel="noopener">${analysis?.image === 'contact.jpg' ? 'SAM contact overlay' : 'Earlier evaluation overlay'}</a>` : ''}
    ${row.status === 'ok' ? `${scores(row)}<a href="${path}/placement.png" target="_blank" rel="noopener"><img class="result-map" src="${path}/placement.png" alt="UMAP map with a star marking this clip"></a>` : `<p>${escape(row.error)}</p>`}
    <div class="detail-links"><a href="${path}/input.mp4" download="${escape(name)}">Save original video</a></div>`;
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

function linkSavedAnalysis() {
  const link = $('saved-analysis');
  if (!link) return;
  const row = state.clips[state.selected];
  const saved = uploadCatalog.find((job) => job.clip_id === row.clip_id && job.status === 'complete');
  link.hidden = !saved;
  if (saved) link.href = `#placement/${saved.id}`;
}

function filterUploads() {
    const term = $('upload-search').value.toLowerCase().trim();
    const uploads = uploadCatalog.filter(job => `${job.clip_id || ''} ${job.name || ''} ${job.region || ''}`.toLowerCase().includes(term));
    $('upload-count').textContent = `${uploads.length} of ${uploadCatalog.length} saved uploads`;
    $('uploads').innerHTML = uploads.map((job) => `<tr><td><a class="clip-button" href="#placement/${job.id}">${escape(job.name || 'Uploaded clip')}</a></td>
      <td>${job.region ? badge({region: job.region}) : job.status === 'running' ? 'Analyzing' : 'Run failed'}</td></tr>`).join('') ||
      '<tr><td colspan="2">No matching uploads.</td></tr>';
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
  if (button) { selectClip(Number(button.dataset.index)); $('detail').scrollIntoView({ block: 'nearest' }); }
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
  showMessage('job-status', 'Saving the clip on this computer…');
  try {
    const { id } = await request('/api/place', { method: 'POST', headers: { ...jobHeaders, 'Content-Type': 'video/mp4',
      'X-Clip-Name': encodeURIComponent(state.file.name) }, body: state.file });
    const row = await trackJob(id, 'job-status');
    const saved = await request(`/api/jobs/${id}`);
    renderPlacement(id, row, state.file.name, saved.analysis);
    history.replaceState(null, '', `#placement/${id}`);
    showMessage('job-status', row.status === 'ok' ? 'Placement saved.' : 'Analysis completed without a placement.');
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
    renderEvaluation(await trackJob(id, 'batch-status'), id);
    showMessage('batch-status', 'Test set completed. Showing the new results.');
  } catch (error) { jobError('batch-status', error); }
  finally { $('batch').disabled = false; $('batch-analysis').hidden = true; }
});
async function openUploadLink() {
  const match = window.location.hash.match(/^#placement(?:\/([a-f0-9]{32}))?$/);
  showPage(document.querySelector(match ? '[data-page="placement"]' : '[data-page="evaluation"]'));
  if (!match) return;
  if (!match[1]) return;
  $('placement-result').innerHTML = '<h2>Placement result</h2><p>Loading saved analysis…</p>';
  showMessage('job-status', '');
  try {
    let job = await request(`/api/jobs/${match[1]}`);
    while (job.status === 'running' && window.location.hash === match[0] && !$('placement').hidden) {
      showAnalysis(match[1], job.name, job.analysis);
      await new Promise(resolve => setTimeout(resolve, 1500));
      job = await request(`/api/jobs/${match[1]}`);
    }
    if (window.location.hash !== match[0] || $('placement').hidden) return;
    $('live-analysis').hidden = true;
    if (job.status === 'complete') renderPlacement(match[1], job.result, job.name || 'Uploaded clip', job.analysis, job.clip_id);
    else {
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
drawUploads();
request('/api/evaluation').then((report) => renderEvaluation(report)).catch((error) => jobError('batch-status', error)).finally(openUploadLink);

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
  } catch (error) { showMessage('heldout-progress', error.message, true); }
  finally { setTimeout(followHeldOut, delay); }
}
followHeldOut();
