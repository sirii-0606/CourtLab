const $ = (id) => document.getElementById(id);

const VERDICTS = {
  GOOD_TECHNIQUE: { label: 'Good technique', style: 'good', color: '#0b6e41' },
  ACCEPTABLE_TECHNIQUE: { label: 'Acceptable', style: 'acceptable', color: '#b45309' },
  POOR_TECHNIQUE: { label: 'Poor technique', style: 'poor', color: '#c2410c' },
  OUT_OF_DISTRIBUTION: { label: 'Out of distribution', style: 'ood', color: '#6d28d9' },
  INSUFFICIENT_EVIDENCE: { label: 'Insufficient evidence', style: 'none', color: '#475569' },
};

const SKELETON_EDGES = [
  ['head', 'l_shoulder', 'head'],
  ['head', 'r_shoulder', 'head'],
  ['l_shoulder', 'r_shoulder', 'torso'],
  ['l_shoulder', 'l_hip', 'torso'],
  ['r_shoulder', 'r_hip', 'torso'],
  ['l_hip', 'r_hip', 'torso'],
  ['l_hip', 'l_knee', 'leg'],
  ['l_knee', 'l_ankle', 'leg'],
  ['r_hip', 'r_knee', 'leg'],
  ['r_knee', 'r_ankle', 'leg'],
  ['l_shoulder', 'l_elbow', 'arm'],
  ['l_elbow', 'l_wrist', 'arm'],
  ['r_shoulder', 'r_elbow', 'arm'],
  ['r_elbow', 'r_wrist', 'arm'],
];

const ANNOTATION_EVENTS = [
  { key: 'stance', label: 'Stance' },
  { key: 'trigger', label: 'Trigger' },
  { key: 'backlift_start', label: 'Backlift Start' },
  { key: 'backlift_peak', label: 'Backlift Peak' },
  { key: 'stride_start', label: 'Stride Start' },
  { key: 'front_foot_plant', label: 'Front-Foot Plant' },
  { key: 'bat_ball_contact', label: 'Bat-Ball Contact', shortcut: 'C', primary: true },
  { key: 'followthrough_end', label: 'Follow-through End' },
  { key: 'action_end', label: 'Action End' },
];

const TECHNIQUE_ATTRIBUTES = [
  'head_stability',
  'footwork_stride',
  'balance_alignment',
  'backlift_bat_path',
  'body_rotation',
];

const appState = {
  runtime: { mode: 'local', backendUrl: '' },
  evaluation: null,
  selectedHorizon: '200',
  selectedActionId: null,
  umapDots: [],
  uploads: [],
  frontFile: null,
  sideFile: null,
  telemetryCache: new Map(),
  annotate: {
    loaded: false,
    manifestParam: '',
    manifestDisplay: '',
    counts: { total: 0, approved: 0, pending: 0, unreviewed: 0 },
    items: [],
    filter: 'all',
    search: '',
    activeActionId: null,
    activeAction: null,
    activePlayback: { front: null, side: null },
    activeAudits: [],
    events: {},
    playbackRate: 0.5,
    frameStepMs: 33.33,
    offsetMs: 0,
    syncing: false,
  },
};

const apiUrl = (path) => {
  if (!path || /^https?:\/\//i.test(path) || !appState.runtime.backendUrl) return path;
  return `${appState.runtime.backendUrl}${path}`;
};

const esc = (v) => String(v ?? '').replace(/[&<>"']/g, (c) => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
})[c]);

const fmt = (v, d = 3) => (Number.isFinite(v) ? Number(v).toFixed(d) : '—');
const pct = (v) => (Number.isFinite(v) ? `${(100 * Number(v)).toFixed(1)}%` : '—');

function verdictBadge(verdict) {
  const info = VERDICTS[verdict] || VERDICTS.INSUFFICIENT_EVIDENCE;
  return `<span class="badge ${info.style}">${esc(info.label)}</span>`;
}

const ATTRIBUTE_LABELS = {
  head_stability: 'Head stability',
  footwork_stride: 'Footwork & stride',
  balance_alignment: 'Balance & alignment',
  backlift_bat_path: 'Backlift & bat path',
  body_rotation: 'Body rotation',
};

function formatAttributeLabel(key) {
  if (ATTRIBUTE_LABELS[key]) return ATTRIBUTE_LABELS[key];
  const s = String(key || '').replace(/_/g, ' ').trim();
  return s ? s.charAt(0).toUpperCase() + s.slice(1) : '—';
}

function formatShotLabel(shot) {
  const s = String(shot || '').replace(/_/g, ' ').trim();
  return s ? s.charAt(0).toUpperCase() + s.slice(1) : '—';
}

function techLabel(level) {
  if (level === 2 || level === 'good') return 'Good';
  if (level === 1 || level === 'acceptable') return 'Acceptable';
  if (level === 0 || level === 'poor') return 'Poor';
  return 'Unknown';
}

function formatMs(ms) {
  if (ms == null || ms === '' || !Number.isFinite(Number(ms))) return 'unset';
  return `${Math.round(Number(ms))} ms`;
}

function parseTechScore(val) {
  if (val === 0 || val === 1 || val === 2) return val;
  if (val === '0' || val === '1' || val === '2') return Number(val);
  return 'unknown';
}

function queueStatus(item) {
  const status = String(item.review_status || '').toLowerCase();
  const coach = item.coach_id ?? item.labels?.technique?.coach_id;
  return status === 'approved' && coach === 'auto_sam3d_v1' ? 'draft' : status;
}

function filterAnnotationQueue(items, filter = 'all', query = '') {
  const q = String(query || '').trim().toLowerCase();
  return (items || []).filter((item) => {
    const status = queueStatus(item);
    if (filter === 'draft' && status !== 'draft') return false;
    if (filter === 'pending' && status !== 'pending') return false;
    if (filter === 'approved' && status !== 'approved' && status !== 'adjudicated') return false;
    if (!q) return true;
    const hay = `${item.action_id || ''} ${item.player_id || ''} ${item.session_id || ''} ${item.labels?.shot_type || ''} ${status}`.toLowerCase();
    return hay.includes(q);
  });
}

function buildAnnotationPayload(formValues, eventsMap) {
  const events = {};
  for (const ev of ANNOTATION_EVENTS) {
    const raw = eventsMap?.[ev.key];
    events[ev.key] = raw == null || raw === '' || !Number.isFinite(Number(raw))
      ? null
      : Math.round(Number(raw) * 100) / 100;
  }
  const attributes = {};
  for (const attr of TECHNIQUE_ATTRIBUTES) {
    attributes[attr] = parseTechScore(formValues?.technique_attributes?.[attr]);
  }
  const payload = {
    reviewer_id: String(formValues?.reviewer_id || 'coach_01').trim() || 'coach_01',
    review_status: String(formValues?.review_status || 'approved'),
    events,
    delivery: {
      line: String(formValues?.delivery_line || 'unknown'),
      length: String(formValues?.delivery_length || 'unknown'),
      pace_category: String(formValues?.delivery_pace || 'unknown'),
    },
    technique_overall: parseTechScore(formValues?.technique_overall),
    technique_attributes: attributes,
    rationale: String(formValues?.rationale || ''),
    contact_class: String(formValues?.contact_class || 'unknown'),
    shot_type: String(formValues?.shot_type || 'other'),
    outcome_class: String(formValues?.outcome_class || 'other_unknown'),
  };
  if (formValues?.blind_mode) payload.blind_mode = true;
  const loRaw = formValues?.contact_earliest_ms;
  const hiRaw = formValues?.contact_latest_ms;
  if (loRaw != null && loRaw !== '' && hiRaw != null && hiRaw !== '' && Number.isFinite(Number(loRaw)) && Number.isFinite(Number(hiRaw))) {
    payload.contact_interval_ms = [Math.round(Number(loRaw) * 100) / 100, Math.round(Number(hiRaw) * 100) / 100];
  }
  return payload;
}

async function fetchJson(path, options) {
  const res = await fetch(apiUrl(path), options);
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || data.error || `Request failed (${res.status})`);
  return data;
}

function setBanner(id, message, isError = false) {
  const el = $(id);
  if (!el) return;
  el.textContent = message;
  el.hidden = !message;
  el.classList.toggle('error', isError);
}

/* ---------------- Navigation & Runtime ---------------- */

function switchPage(pageId) {
  document.querySelectorAll('.nav').forEach((btn) => {
    const active = btn.dataset.page === pageId;
    btn.classList.toggle('active', active);
    if (active) btn.setAttribute('aria-current', 'page');
    else btn.removeAttribute('aria-current');
  });
  document.querySelectorAll('.page').forEach((sec) => { sec.hidden = sec.id !== pageId; });
  if (typeof window !== 'undefined' && typeof window.scrollTo === 'function') {
    window.scrollTo(0, 0);
  }
  for (const id of ['upload-studio','eval-studio']) $(id)?._stop?.();
  if (pageId !== 'analyze') document.querySelectorAll('.clip-slot video').forEach(v => v.pause());
  const titles = {
    analyze: 'Analysis Studio',
    evaluation: 'Benchmarks & Ablations',
    annotate: 'Manual Annotation Studio',
  };
  $('breadcrumb').textContent = titles[pageId] || 'Analysis Studio';
  if (pageId !== 'annotate') {
    pauseAnnotationVideos();
  }
  if (pageId === 'evaluation') {
    drawHorizonChart();
    drawUmap();
    $("eval-studio")._redraw?.();
  } else if (pageId === 'annotate' && !appState.annotate.loaded) {
    loadAnnotationQueue();
    loadAnnotationAgreement();
  }
}

const icons = {
  play: 'M5 5a2 2 0 0 1 3-1l12 7q1 1 0 2L8 20a2 2 0 0 1-3-1Z',
  chart:'M4 20V12M11 20V4M18 20V8',
  edit:'m4 16 12-12 4 4L8 20H4ZM13 7l4 4',
  help:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0ZM9 9a3 3 0 1 1 4 3q-1 .5-1 2M12 17h.01',
  close:'m6 6 12 12M6 18 18 6',
  pulse:'M1 12h6l3-9 4 18 3-9h6',
  upload:'M4 16v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3M7 9l5-5 5 5M12 4v12',
  camera:'M3 5h11q2 0 2 2v10q0 2-2 2H3q-2 0-2-2V7q0-2 2-2Zm13 5 6-4v12l-6-4',
  refresh:'M20 5v5h-5M4 19v-5h5M20 10a8 8 0 0 0-15-2m-1 6a8 8 0 0 0 15 2',
  book:'M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14',
  tune:'M3 7h4m4 0h10M3 17h10m4 0h4M7 7a2 2 0 1 0 4 0 2 2 0 1 0-4 0M13 17a2 2 0 1 0 4 0 2 2 0 1 0-4 0',
  down:'m6 9 6 6 6-6',arrow:'M4 12h16m-6-6 6 6-6 6',
  pose:'M10 4a2 2 0 1 1 4 0 2 2 0 1 1-4 0M3 8l9 2 9-2M12 10v4m-5 7 5-7 5 7',
  track:'M3 18Q13-4 21 13M16 14l5-1 1-5M2 18a2 2 0 1 0 4 0 2 2 0 1 0-4 0',
  layers:'m2 7 10-5 10 5-10 5ZM2 12l10 5 10-5M2 17l10 5 10-5'
};
function icon(key) {
  return `<svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"><path d="${icons[key]}"/></svg>`;
}
function forecastWindow(telemetry, prediction, horizonMs) {
  const all = telemetry?.frames || [];
  const series = telemetry?.prediction_timeline || [];
  const limit = prediction?.prediction_time_ms;
  const end = Number.isFinite(limit)
    ? all.findLastIndex(frame => frame.timestamp_ms <= limit + 0.005)
    : (horizonMs ? -1 : telemetry?.pre_contact_last_step ?? all.length - 1);
  const frames = horizonMs ? all.slice(0, end + 1) : all;
  const timeline = horizonMs ? series.slice(0, end + 1) : series;
  const preLast = Math.max(0, Math.min(frames.length - 1, telemetry?.pre_contact_last_step ?? frames.length - 1));
  return {frames, timeline, preLast, selectedStep: Math.max(0, Math.min(end, preLast))};
}

function isGraded(pred) {
  return ['GOOD_TECHNIQUE','ACCEPTABLE_TECHNIQUE','POOR_TECHNIQUE'].includes(pred?.shot_verdict)
    && (!pred.status || pred.status === 'prediction_available' || pred.status === 'complete');
}
function forecastName(dist) {
  const entries = Object.entries(dist || {}).sort((a,b)=>b[1]-a[1]);
  if (entries.length<2 || entries[0][1]<0.50 || entries[0][1]-entries[1][1]<0.15) return null;
  return formatShotLabel(entries[0][0]);
}
function shotResult(pred) {
  if (!isGraded(pred)) return null;
  if (pred.player_forecast?.result) return pred.player_forecast.result;
  if (['good','bad'].includes(pred.shot_result)) return pred.shot_result;
  // Older saved jobs contain only the normalized technique score.
  if (!Number.isFinite(pred.good_vs_bad_score)) return null;
  return pred.good_vs_bad_score >= 0.5 ? 'good' : 'bad';
}
function shotLabel(pred) {
  const result = shotResult(pred);
  return result ? (result === 'good' ? 'Good shot' : 'Bad shot') : 'Unable to grade';
}
function executionGradeLabel(pred) {
  if (!isGraded(pred)) return 'Unable to grade';
  if (pred.shot_verdict === 'GOOD_TECHNIQUE') return 'Good execution';
  if (pred.shot_verdict === 'ACCEPTABLE_TECHNIQUE') return 'Acceptable execution';
  if (pred.shot_verdict === 'POOR_TECHNIQUE') return 'Poor execution';
  return 'Unable to grade';
}
function bindWorkspace() {
  document.querySelectorAll('[data-icon]').forEach(el => { el.innerHTML = icon(el.dataset.icon); });
  for (const id of ['help','guide-link']) $(id).onclick = () => $('guide').showModal();
  $('refresh-jobs').onclick = loadSavedJobs;
  for (const view of ['front','side']) {
    const video = $(view + '-preview');
    const clear = document.querySelector('[data-remove="'+view+'"]');
    video.onerror = () => {
      if (!video.hasAttribute('src')) return;
      video.hidden = true;
      $('upload-status').textContent = 'Preview unavailable in this browser. You can still analyze this file.';
    };
    clear.onclick = () => {
      releasePreview(view);
      const input = $(view+'-file');
      input.value = '';
      appState[view+'File'] = null;
      $(view+'-filename').textContent = view === 'front' ? 'Add front view' : 'Upload batting video';
      $('drop-'+view).classList.remove('has-file');
      clear.parentElement.hidden = true;
      updateUploadButton();
    };
  }
  $('open-example').onclick = async () => {
    try {
      let tel;
      if (appState.runtime.exampleReady) {
        tel = await fetchJson('/api/example');
        for (const f of tel.frames) for (const view of ['front','side']) {
          if (f[view]?.frame_image) f[view].frame_image = '/api/example/'+view+'/'+f[view].frame_image;
        }
      } else {
        const row = appState.evaluation?.actions.find(r => r.telemetry_url);
        if (!row) throw new Error('No example available. Run demo-setup first.');
        tel = await fetchJson(row.telemetry_url);
      }
      await showResult({title: 'Sample · ' + tel.action_id, prediction: tel.headline_prediction,
        contactMs: tel.contact_ms, contactSource: tel.contact_source || (appState.runtime.exampleReady ? 'auto_estimated' : 'annotated'), telemetry: tel});
    } catch (err) { $('upload-status').textContent = err.message; }
  };
}
function releasePreview(view) {
  const video = $(view+'-preview');
  if (video.src) URL.revokeObjectURL(video.src);
  video.removeAttribute('src');
  video.load();
  video.hidden = true;
  $('upload-status').textContent = '';
}
async function showResult(config) {
  const host = $('upload-studio');
  await mountVideoStudio(host,config);
  host.focus({preventScroll:true});
  host.scrollIntoView({block:'start'});
}

function bindEvents() {
  bindWorkspace();
  document.querySelectorAll('.nav').forEach((btn) => {
    btn.addEventListener('click', () => {
      location.hash = btn.dataset.page;
    });
  });

  bindDropzone('drop-front', 'front-file', 'front-filename', 'frontFile');
  bindDropzone('drop-side', 'side-file', 'side-filename', 'sideFile');

  $('analyze-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    if (!(appState.frontFile || appState.sideFile)) return;
    const submit = $('analyze-submit');
    const progress = $('job-progress');
    if (appState.busy) return;
    const studio = $('upload-studio');
    studio._stop?.();
    studio._render = null;
    studio.replaceChildren();
    appState.busy = true;
    submit.disabled = true;
    document.querySelectorAll('.clip-slot video').forEach(v => v.pause());
    document.querySelectorAll('#analyze-form input,#analyze-form select,.clip-tools button').forEach(el => { el.disabled = true; });
    progress.hidden = false;
    progress.value = 10;
    $('upload-status').textContent = 'Uploading video(s)…';

    try {
      const fd = new FormData();
      if (appState.frontFile) fd.append('front_video', appState.frontFile);
      if (appState.sideFile) fd.append('side_video', appState.sideFile);
      fd.append('action_name', $('input-name').value || appState.frontFile?.name || appState.sideFile?.name || 'Batting clip');
      fd.append('player_id', $('input-player').value.trim() || 'P_UPLOAD');
      fd.append('handedness', $('input-handedness').value);
      fd.append('offset_ms', $('input-offset').value || '0');

      const { id } = await fetchJson('/api/analyze', { method: 'POST', body: fd });
      for (;;) {
        const job = await fetchJson(`/api/jobs/${id}`);
        if (job.progress?.percent) progress.value = job.progress.percent;
        $('upload-status').textContent = job.progress?.stage || 'Analyzing…';
        if (job.status === 'complete') {
          $('upload-status').textContent = `Analysis complete`;
          await openJob(id);
          await loadSavedJobs();
          break;
        }
        if (job.status === 'failed') {
          throw new Error(job.error || 'Video analysis failed.');
        }
        await new Promise((r) => setTimeout(r, 900));
      }
    } catch (err) {
      $('upload-status').textContent = err.message;
      await loadSavedJobs();
    } finally {
      appState.busy = false;
      document.querySelectorAll('#analyze-form input,#analyze-form select,.clip-tools button').forEach(el => { el.disabled = false; });
      progress.hidden = true;
      updateUploadButton();
    }
  });

  $('horizon-tabs').addEventListener('click', (e) => {
    const btn = e.target.closest('[data-horizon]');
    if (!btn) return;
    appState.selectedHorizon = btn.dataset.horizon;
    renderHorizonTabs();
    renderKpis();
    renderConfusionAndAbstentions();
    drawHorizonChart();
    renderAblations();
    renderActionTable();
    if (appState.selectedActionId) selectHeldOutAction(appState.selectedActionId);
  });

  window.addEventListener('resize', () => {
    for (const id of ['upload-studio','eval-studio']) $(id)?._redraw?.();
    if (!$('evaluation')?.hidden) {
      drawHorizonChart();
      drawUmap();
    }
  });

  $('search-actions').addEventListener('input', renderActionTable);
  $('filter-verdict').addEventListener('change', renderActionTable);

  $('action-rows').addEventListener('click', (e) => {
    const target = e.target.closest('[data-action-id]');
    if (target) {
      selectHeldOutAction(target.dataset.actionId);
      $('eval-studio').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  });

  $('saved-jobs-rows').addEventListener('click', (e) => {
    const btn = e.target.closest('[data-job-id]');
    if (btn) openJob(btn.dataset.jobId);
  });

  const umapCanvas = $('umap-canvas');
  const findNearestUmapDot = (offsetX, offsetY) => appState.umapDots
    .map((dot) => ({ ...dot, dist: Math.hypot(offsetX - dot.x, offsetY - dot.y) }))
    .sort((a, b) => a.dist - b.dist)[0];
  umapCanvas.addEventListener('click', ({ offsetX, offsetY }) => {
    const closest = findNearestUmapDot(offsetX, offsetY);
    if (closest && closest.dist <= 14) selectHeldOutAction(closest.actionId);
  });
  umapCanvas.addEventListener('mousemove', ({ offsetX, offsetY }) => {
    const wrap = $('umap-wrap');
    if (!wrap) return;
    let tip = wrap.querySelector('.umap-tooltip');
    const closest = findNearestUmapDot(offsetX, offsetY);
    if (closest && closest.dist <= 14) {
      umapCanvas.style.cursor = 'pointer';
      if (!tip) {
        tip = document.createElement('div');
        tip.className = 'umap-tooltip';
        wrap.appendChild(tip);
      }
      tip.hidden = false;
      tip.style.left = `${Math.max(70, Math.min(wrap.clientWidth - 70, closest.x + 16))}px`;
      tip.style.top = `${Math.max(36, closest.y + 14)}px`;
      tip.innerHTML = `<strong class="mono">${esc(closest.actionId)}</strong> · ${esc(closest.playerId)}<br>${esc(closest.shotLabel)} · ${esc(closest.verdictLabel)}`;
    } else {
      umapCanvas.style.cursor = 'default';
      if (tip) tip.hidden = true;
    }
  });
  umapCanvas.addEventListener('mouseleave', () => {
    const tip = $('umap-wrap')?.querySelector('.umap-tooltip');
    if (tip) tip.hidden = true;
  });

  window.addEventListener('hashchange', handleHash);
  bindAnnotationEvents();
}

function resolveDefaultReviewerId() {
  const configured = String(appState.runtime?.defaultReviewerId || '').trim();
  if (configured) return configured;
  try {
    const saved = String(window.localStorage?.getItem('pitchlab.reviewer_id') || '').trim();
    if (saved) return saved;
  } catch (_) {
    // Ignore storage access restrictions
  }
  return 'coach_01';
}

function applyAutoReviewerId() {
  const input = $('ann-reviewer-id');
  if (!input) return;
  const configured = String(appState.runtime?.defaultReviewerId || '').trim();
  const resolved = resolveDefaultReviewerId();
  input.value = resolved;
  input.readOnly = Boolean(configured);
  const tag = $('ann-reviewer-auto-tag');
  if (tag) {
    tag.textContent = configured ? '(auto · single reviewer)' : '(saved)';
  }
}

async function loadRuntime() {
  try {
    const info = await fetchJson('/api/runtime');
    if (info.mode) appState.runtime.mode = info.mode;
    if (info.backendUrl) appState.runtime.backendUrl = String(info.backendUrl).replace(/\/+$/, '');
    if (info.defaultReviewerId) {
      appState.runtime.defaultReviewerId = String(info.defaultReviewerId).trim();
    }
    applyAutoReviewerId();
    const badge = $('runtime-badge');
    if (badge) {
      appState.runtime.exampleReady = Boolean(info.exampleReady);
      appState.runtime.ready = info.bundle_ready !== false && info.mode !== 'archive';
      $('open-example').disabled = !info.exampleReady;
      const isDemoPilot = info.bundleName === 'cricketlab-pilot.joblib' || info.bundleName === 'pitchlab-pilot.joblib';
      if (isDemoPilot) {
        $('analyze-submit').firstChild.nodeValue = 'Analyze with demo model ';
        $('analyze-submit').title = 'This local pilot uses deterministic mock predictions for testing.';
      }
      const text = info.mode === 'archive' ? 'Archive' : info.mode === 'cloud' ? 'Cloud GPU'
        : !info.bundle_ready ? 'Model offline' : isDemoPilot ? 'Demo pilot' : info.bundleName === 'full_model.joblib' ? 'Full model' : 'Local model';
      badge.title = info.bundleName || text;
      badge.innerHTML = `<span class="pulse" aria-hidden="true"></span><span>${text}</span>`;
    }
  } catch (_) {
    // Keep default local badge
  }
}

/* ---------------- Held-Out Multi-Horizon Evaluation ---------------- */

function renderHorizonTabs() {
  const ev = appState.evaluation;
  if (!ev) return;
  const horizons = ev.horizons_ms || [500, 300, 200, 100];
  if (!horizons.map(String).includes(appState.selectedHorizon)) {
    appState.selectedHorizon = String(ev.summary?.primary_horizon_ms ?? horizons[0]);
  }
  $('horizon-tabs').innerHTML = horizons.map((h) => {
    const active = String(h) === appState.selectedHorizon;
    return `<button type="button" class="horizon-btn${active ? ' active' : ''}" data-horizon="${h}">${h} ms pre-contact</button>`;
  }).join('');
}

function renderKpis() {
  const ev = appState.evaluation;
  if (!ev) return;
  const h = appState.selectedHorizon;
  const m = ev.by_horizon?.[h];
  if (!m) return;
  const maeCi = m.technique?.expected_grade_mae_ci95;
  const maeSub = maeCi?.low != null
    ? `95% player CI: ${fmt(maeCi.low, 3)}–${fmt(maeCi.high, 3)} · Argmax MAE ${fmt(m.technique?.argmax_mae, 3)}`
    : `0–2 ordinal scale · Argmax MAE ${fmt(m.technique?.argmax_mae, 3)}`;
  const f1Ci = m.technique?.macro_f1_ci95;
  const f1Sub = f1Ci?.low != null ? `95% player CI: ${fmt(f1Ci.low, 2)}–${fmt(f1Ci.high, 2)}` : `${m.players} independent players`;
  $('kpi-grid').innerHTML = [
    ['Expected-Grade MAE (0–2)', fmt(m.technique?.expected_grade_mae, 3), maeSub],
    ['Technique Weighted <span class="keep-case">κ</span>', fmt(m.technique?.weighted_kappa, 3), `Brier ${fmt(m.technique?.brier, 3)} · ECE ${fmt(m.technique?.ece, 3)}`],
    ['AURC (Risk–Coverage)', fmt(m.aurc?.aurc, 3), `E-AURC ${fmt(m.aurc?.e_aurc, 3)} · Macro F1 ${fmt(m.technique?.macro_f1, 3)}`],
    ['Contact / Shot F1', `${fmt(m.contact?.macro_f1, 3)} / ${fmt(m.shot_type?.macro_f1, 3)}`, `Horizon: ${h} ms before impact`],
    ['Prediction Coverage', pct(m.coverage), `OOD: ${pct(m.ood_rejection_rate)} · Abstentions: ${(m.abstentions || []).length}`],
  ].map(([labelHtml, val, sub]) => `
    <div class="kpi">
      <div class="label">${labelHtml}</div>
      <div class="value mono">${esc(val)}</div>
      <div class="sub">${esc(sub)}</div>
    </div>
  `).join('');
}

function renderConfusionAndAbstentions() {
  const ev = appState.evaluation;
  const h = appState.selectedHorizon;
  const m = ev?.by_horizon?.[h];
  const cmBody = $('confusion-table');
  const absList = $('abstentions-list');
  if (!m || !cmBody || !absList) return;

  const cm = m.technique?.confusion_matrix;
  if (cm) {
    cmBody.innerHTML = ['poor', 'acceptable', 'good'].map((truthKey, idx) => `
      <tr>
        <td><strong>${esc(techLabel(idx))} (${idx})</strong></td>
        <td class="mono num">${cm[truthKey]?.poor ?? 0}</td>
        <td class="mono num">${cm[truthKey]?.acceptable ?? 0}</td>
        <td class="mono num">${cm[truthKey]?.good ?? 0}</td>
      </tr>
    `).join('');
  } else {
    cmBody.innerHTML = '<tr><td colspan="4">Confusion matrix unavailable.</td></tr>';
  }

  const gvp = m.technique?.secondary_good_vs_poor;
  const disc = $('good-vs-poor-disclosure');
  if (disc) {
    disc.textContent = gvp
      ? `Secondary Good-vs-Poor omits ${gvp.omitted_acceptable_count} Acceptable grade(s) (${pct(gvp.omitted_acceptable_rate)})`
      : 'Acceptable kept as its own class';
  }

  const abs = m.abstentions || [];
  if ($('abstention-count')) $('abstention-count').textContent = String(abs.length);
  absList.innerHTML = abs.map((row) => `
    <li>
      <strong class="mono">${esc(row.action_id)}</strong> (${esc(row.player_id)}) ·
      <span class="mono">${esc(row.status)}</span>
      ${row.status_reason ? ` · ${esc(row.status_reason)}` : ''}
    </li>
  `).join('') || '<li>No abstentions at this horizon (100% coverage).</li>';
}

async function loadMovementAnalysis() {
  const panel = $('movement-panel');
  const tbody = $('movement-rows');
  if (!panel || !tbody) return;
  try {
    const mov = await fetchJson('/api/movement-analysis');
    if (!mov?.available || !mov.shared_trends) {
      panel.hidden = true;
      return;
    }
    panel.hidden = false;
    if ($('movement-summary-note') && mov.summary) {
      $('movement-summary-note').textContent =
        `${mov.summary.total_records} pre-impact delivery measurements across ${mov.summary.players} batter(s) · `
        + `Estimated cells: ${mov.summary.estimated_player_cells}, Inconclusive/sparse: ${mov.summary.inconclusive_player_cells}. `
        + 'Observational associations only; baseline stance differences carry no penalty.';
    }
    tbody.innerHTML = Object.entries(mov.shared_trends).map(([key, row]) => {
      const ci = row.spearman_rho_ci95;
      const rhoText = row.spearman_rho != null
        ? `${row.spearman_rho >= 0 ? '+' : ''}${fmt(row.spearman_rho, 3)}${ci?.low != null ? ` [${fmt(ci.low, 2)}, ${fmt(ci.high, 2)}]` : ''}`
        : 'Inconclusive';
      const lobo = row.leave_one_batter_out;
      const loboText = lobo?.min_rho != null
        ? `${fmt(lobo.min_rho, 2)}..${fmt(lobo.max_rho, 2)} (${lobo.sign_consistent ? 'consistent' : 'mixed'})`
        : '—';
      const cs = row.cross_session_persistence;
      const csText = cs?.persistence_rate != null
        ? `${cs.matching_sign_sessions}/${cs.eligible_sessions} sessions (${pct(cs.persistence_rate)})`
        : 'Insufficient sessions';
      return `<tr>
        <td><strong>${esc(row.label || key)}</strong></td>
        <td class="mono num">${esc(rhoText)}</td>
        <td class="mono num">${esc(loboText)}</td>
        <td>${esc(csText)}</td>
        <td class="mono num">${(row.exceptions || []).length}</td>
      </tr>`;
    }).join('');
  } catch (_) {
    panel.hidden = true;
  }
}

function drawHorizonChart() {
  const canvas = $('horizon-chart');
  const ev = appState.evaluation;
  if (!canvas || !ev?.by_horizon) return;
  const w = canvas.clientWidth || 540;
  const h = canvas.clientHeight || 260;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);

  const horizons = [...(ev.horizons_ms || [500, 300, 200, 100])].sort((a, b) => b - a);
  const padL = 46, padR = 20, padT = 22, padB = 34;
  const pw = w - padL - padR, ph = h - padT - padB;
  const xAt = (i) => padL + (horizons.length > 1 ? (i / (horizons.length - 1)) * pw : pw / 2);
  const yAt = (val) => padT + ph * (1 - Math.max(0, Math.min(1, val || 0)));

  ctx.clearRect(0, 0, w, h);
  ctx.font = '11px ui-monospace, monospace';
  ctx.strokeStyle = 'rgba(17, 36, 26, 0.1)';
  ctx.fillStyle = '#4b6356';
  for (let g = 0; g <= 4; g++) {
    const val = g * 0.25;
    const gy = yAt(val);
    ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(w - padR, gy); ctx.stroke();
    ctx.textAlign = 'right';
    ctx.fillText(val.toFixed(2), padL - 6, gy + 4);
  }

  const plotLine = (values, color, label, legendX) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.textAlign = 'left';
    ctx.lineWidth = 2.5;
    ctx.lineJoin = 'round';
    ctx.beginPath();
    values.forEach((v, i) => {
      const x = xAt(i), y = yAt(v);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    values.forEach((v, i) => {
      const x = xAt(i), y = yAt(v);
      const isSelected = String(horizons[i]) === appState.selectedHorizon;
      ctx.beginPath();
      ctx.arc(x, y, isSelected ? 6 : 3.8, 0, Math.PI * 2);
      ctx.fill();
      if (isSelected) {
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.strokeStyle = color;
      }
    });
    ctx.fillText(label, legendX, 13);
    ctx.restore();
  };

  const techF1 = horizons.map((hz) => ev.by_horizon[String(hz)]?.technique?.macro_f1 ?? 0);
  const contactF1 = horizons.map((hz) => ev.by_horizon[String(hz)]?.contact?.macro_f1 ?? 0);
  const shotF1 = horizons.map((hz) => ev.by_horizon[String(hz)]?.shot_type?.macro_f1 ?? 0);

  plotLine(techF1, '#0b6e41', '■ Technique', padL);
  plotLine(contactF1, '#0891b2', '■ Contact', padL + 95);
  plotLine(shotF1, '#7c3aed', '■ Shot', padL + 173);

  ctx.textAlign = 'center';
  ctx.fillStyle = '#4b6356';
  horizons.forEach((hz, i) => {
    const x = xAt(i);
    ctx.fillText(`${hz}ms`, x, h - 12);
    if (String(hz) === appState.selectedHorizon) {
      ctx.save();
      ctx.strokeStyle = 'rgba(11, 110, 65, 0.35)';
      ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, h - padB); ctx.stroke();
      ctx.restore();
    }
  });
}

function drawUmap() {
  const canvas = $('umap-canvas');
  const ev = appState.evaluation;
  if (!canvas || !ev?.actions) return;
  const w = canvas.clientWidth || 500;
  const h = canvas.clientHeight || 260;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  const placed = ev.actions.filter((a) => a.headline?.umap_coordinates?.length === 2);
  if (!placed.length) {
    ctx.fillStyle = '#4b6356';
    ctx.font = '13px system-ui, sans-serif';
    ctx.fillText('UMAP coordinates unavailable (fit requires >= 4 training references).', 16, 40);
    return;
  }

  const xs = placed.map((a) => a.headline.umap_coordinates[0]);
  const ys = placed.map((a) => a.headline.umap_coordinates[1]);
  const x0 = Math.min(...xs) - 1, x1 = Math.max(...xs) + 1;
  const y0 = Math.min(...ys) - 1, y1 = Math.max(...ys) + 1;
  const xAt = (x) => 38 + (w - 58) * (x - x0) / Math.max(x1 - x0, 1e-4);
  const yAt = (y) => h - 32 - (h - 48) * (y - y0) / Math.max(y1 - y0, 1e-4);

  ctx.strokeStyle = 'rgba(17, 36, 26, 0.1)';
  for (let i = 0; i <= 4; i++) {
    const dx = xAt(x0 + (i / 4) * (x1 - x0));
    ctx.beginPath(); ctx.moveTo(dx, yAt(y0)); ctx.lineTo(dx, yAt(y1)); ctx.stroke();
    const dy = yAt(y0 + (i / 4) * (y1 - y0));
    ctx.beginPath(); ctx.moveTo(xAt(x0), dy); ctx.lineTo(xAt(x1), dy); ctx.stroke();
  }

  appState.umapDots = [];
  for (const row of placed) {
    const x = xAt(row.headline.umap_coordinates[0]);
    const y = yAt(row.headline.umap_coordinates[1]);
    const selected = row.action_id === appState.selectedActionId;
    const vInfo = VERDICTS[row.headline.shot_verdict] || VERDICTS.INSUFFICIENT_EVIDENCE;
    ctx.fillStyle = vInfo.color;
    ctx.globalAlpha = selected ? 1.0 : 0.88;
    ctx.beginPath(); ctx.arc(x, y, selected ? 7.5 : 5.2, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = selected ? '#0f2924' : '#ffffff';
    ctx.lineWidth = selected ? 2.4 : 1.2;
    ctx.stroke();
    appState.umapDots.push({
      x,
      y,
      actionId: row.action_id,
      playerId: row.player_id || '—',
      shotLabel: formatShotLabel(row.truth?.shot_type),
      verdictLabel: vInfo.label,
    });
  }
  ctx.globalAlpha = 1.0;
  ctx.fillStyle = '#546a67';
  ctx.font = '10px ui-monospace, monospace';
  ctx.textAlign = 'center';
  ctx.fillText('UMAP 1', w / 2, h - 8);
  ctx.save();
  ctx.translate(12, h / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText('UMAP 2', 0, 0);
  ctx.restore();

  const counts = {};
  placed.forEach((a) => {
    const v = a.headline.shot_verdict;
    counts[v] = (counts[v] || 0) + 1;
  });
  $('umap-legend').innerHTML = Object.entries(VERDICTS)
    .filter(([k]) => counts[k])
    .map(([k, info]) => `<span><i class="dot" style="background:${info.color}"></i> ${esc(info.label)} (${counts[k]})</span>`)
    .join('');
}

function renderAblations() {
  const abl = appState.evaluation?.ablations;
  const tbody = $('ablation-rows');
  if (!tbody) return;
  if (!abl?.experiments?.length) {
    tbody.innerHTML = '<tr><td colspan="9">Run `python -m cricketlab ablate` to populate Baselines 0–5.</td></tr>';
    return;
  }
  const comparison = $('dino-comparison');
  const h = appState.selectedHorizon;
  const base = abl.experiments.find(e => e.experiment === 'Baseline 5')?.by_horizon?.[h];
  const candidate = abl.validation_candidate || 'Full Model';
  const full = abl.experiments.find(e => e.experiment === candidate)?.by_horizon?.[h];
  const strongestBase = abl.strongest_validation_baseline;
  const pairedFull = abl.paired_vs_strongest_baseline?.[candidate]?.[h];
  comparison.hidden = true;
  if (base && full) {
    comparison.hidden = false;
    const change = (key) => {
      if (![full[key], base[key]].every(Number.isFinite)) return 'unavailable';
      const delta = full[key] - base[key];
      return fmt(base[key]) + ' → ' + fmt(full[key]) + ' (' + (delta > 0 ? '+' : '') + fmt(delta) + ')';
    };
    const pairedHtml = pairedFull?.expected_grade_mae
      ? `<span>Paired MAE vs ${esc(strongestBase)} (${pairedFull.common_actions} common): ${fmt(pairedFull.expected_grade_mae.diff_model_minus_baseline, 3)}`
        + `${pairedFull.expected_grade_mae.diff_ci95?.low != null ? ` [95% CI ${fmt(pairedFull.expected_grade_mae.diff_ci95.low, 3)}, ${fmt(pairedFull.expected_grade_mae.diff_ci95.high, 3)}]` : ''}</span>`
      : '';
    const phase = abl.test_evaluated === false ? 'Validation only' : 'Evaluation';
    const primary = Number(h) === abl.primary_horizon_ms && abl.primary_decision;
    comparison.innerHTML = `<b>${phase} at ${esc(h)} ms · Baseline 5 → ${esc(candidate)}</b>
      <span>Expected grade MAE ${change('technique_expected_mae')}</span>
      <span>Coverage ${pct(base.coverage)} → ${pct(full.coverage)}</span>
      <span>Technique F1 ${change('technique_macro_f1')}</span>
      <span>Contact F1 ${change('contact_macro_f1')}</span>
      ${pairedHtml}
      ${primary ? `<strong>${primary.meets_evidence_criteria ? 'Numeric criteria met' : 'Evidence inconclusive'}</strong>` : ''}
      <small>Lower MAE is better. ${strongestBase === 'Baseline 0b' ? 'Baseline 0b uses the annotated shot family.' : ''}
      ${abl.test_evaluated === false ? 'The test set remains sealed.' : ''}</small>`;
  }
  const bestOf = (getter) => {
    const vals = abl.experiments.map(getter).filter(Number.isFinite);
    return vals.length ? Math.max(...vals) : -Infinity;
  };
  const best500 = bestOf((e) => e.by_horizon?.['500']?.technique_macro_f1);
  const best300 = bestOf((e) => e.by_horizon?.['300']?.technique_macro_f1);
  const best200 = bestOf((e) => e.by_horizon?.['200']?.technique_macro_f1);
  const best100 = bestOf((e) => e.by_horizon?.['100']?.technique_macro_f1);
  const bestC200 = bestOf((e) => e.by_horizon?.['200']?.contact_macro_f1);
  const cell = (val, best) => `<td class="mono num${Number.isFinite(val) && val >= best - 1e-6 ? ' ablation-best' : ''}">${fmt(val, 3)}</td>`;

  tbody.innerHTML = abl.experiments.map((exp) => `
    <tr class="${exp.experiment === 'Full Model' ? 'row-highlight' : ''}">
      <td><strong>${esc(exp.experiment)}</strong></td>
      <td class="desc-cell">${esc(exp.name)}</td>
      <td class="mono">${esc(exp.temporal_encoder)}</td>
      <td><span class="pill-yn ${exp.enable_dino ? 'yes' : 'no'}">${exp.enable_dino ? 'Yes' : 'No'}</span></td>
      ${cell(exp.by_horizon?.['500']?.technique_macro_f1, best500)}
      ${cell(exp.by_horizon?.['300']?.technique_macro_f1, best300)}
      ${cell(exp.by_horizon?.['200']?.technique_macro_f1, best200)}
      ${cell(exp.by_horizon?.['100']?.technique_macro_f1, best100)}
      ${cell(exp.by_horizon?.['200']?.contact_macro_f1, bestC200)}
    </tr>
  `).join('');
}

function renderActionTable() {
  const ev = appState.evaluation;
  if (!ev?.actions) return;
  const query = $('search-actions').value.trim().toLowerCase();
  const verdictFilter = $('filter-verdict').value;
  const h = appState.selectedHorizon;

  const filtered = ev.actions.filter((row) => {
    const pred = row.horizons?.[h];
    const verdict = pred?.shot_verdict || '';
    if (verdictFilter && verdict !== verdictFilter) return false;
    if (!query) return true;
    return `${row.action_id} ${row.player_id} ${row.truth?.shot_type} ${verdict}`.toLowerCase().includes(query);
  });

  $('action-count').textContent = `Showing ${filtered.length} of ${ev.actions.length} held-out batting actions at ${h} ms pre-contact.`;
  $('action-rows').innerHTML = filtered.map((row) => {
    const pred = row.horizons?.[h];
    const selected = row.action_id === appState.selectedActionId;
    return `<tr class="action-row-clickable${selected ? ' selected' : ''}" data-action-id="${esc(row.action_id)}">
      <td><button type="button" class="link-btn" data-action-id="${esc(row.action_id)}">${esc(row.action_id)}</button></td>
      <td class="mono">${esc(row.player_id)}</td>
      <td>${esc(formatShotLabel(row.truth?.shot_type))}</td>
      <td>${esc(techLabel(row.truth?.technique))} / ${esc(row.truth?.contact || '—')}</td>
      <td>${pred?.shot_verdict ? verdictBadge(pred.shot_verdict) : 'Unavailable'}</td>
      <td class="mono num">${isGraded(pred) ? pct(pred.good_vs_bad_score) : '—'}</td>
      <td class="mono num">${isGraded(pred) ? pct(pred.contact?.clean) : '—'}</td>
    </tr>`;
  }).join('') || '<tr><td colspan="7">No batting actions match your filter.</td></tr>';
}

function selectHeldOutAction(actionId) {
  const ev = appState.evaluation;
  if (!ev) return;
  const row = ev.actions.find((a) => a.action_id === actionId) || ev.actions[0];
  if (!row) return;
  appState.selectedActionId = row.action_id;
  const h = appState.selectedHorizon;
  const horizonSlice = row.horizons?.[h];
  const activePred = horizonSlice?.shot_verdict ? {
    ...horizonSlice, action_id:row.action_id,
    prediction_time_ms: horizonSlice.prediction_time_ms ?? (row.contact_ms != null && horizonSlice.effective_lead_time_ms != null
      ? row.contact_ms - horizonSlice.effective_lead_time_ms : null),
  } : null;
  renderActionTable();
  drawUmap();
  mountVideoStudio($('eval-studio'), {
    actionId: row.action_id,
    title: `${row.action_id} · Player ${row.player_id}`,
    contactMs: row.contact_ms,
    contactSource: 'annotated',
    horizonMs: row.horizons?.[h] ? h : null,
    prediction: activePred,
    truth: row.truth,
    allowReview: true,
    telemetryUrl: row.telemetry_url ? apiUrl(row.telemetry_url) : null,
    plotUrl: row.plot_url ? apiUrl(row.plot_url) : null,
    frontPlaybackUrl: row.has_front ? apiUrl(`/media/actions/${row.action_id}/playback/front`) : null,
    sidePlaybackUrl: row.has_side ? apiUrl(`/media/actions/${row.action_id}/playback/side`) : null,
  });
}

/* ---------------- PitchLab Synchronized Pre-Contact Video Studio ---------------- */

function heatmapRgb(t) {
  const c = Math.max(0, Math.min(1, t));
  if (c < 0.5) {
    const u = c * 2;
    return [Math.round(15 + 10 * u), Math.round(60 + 140 * u), Math.round(140 + 75 * u)];
  }
  const u = (c - 0.5) * 2;
  return [Math.round(25 + 225 * u), Math.round(200 - 110 * u), Math.round(215 - 160 * u)];
}

function drawDinoOverlay(ctx, dino, alpha) {
  if (!dino?.patch_l2_norms?.length || alpha <= 0) return;
  const norms = dino.patch_l2_norms;
  const rows = norms.length, cols = norms[0].length;
  let min = Infinity, max = -Infinity;
  norms.forEach((r) => r.forEach((v) => { if (v < min) min = v; if (v > max) max = v; }));
  if (max <= min) return;
  const off = document.createElement('canvas');
  off.width = cols; off.height = rows;
  const octx = off.getContext('2d');
  const img = octx.createImageData(cols, rows);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const t = (norms[r][c] - min) / (max - min);
      const [rr, gg, bb] = heatmapRgb(t);
      const idx = (r * cols + c) * 4;
      img.data[idx] = rr; img.data[idx + 1] = gg; img.data[idx + 2] = bb;
      img.data[idx + 3] = Math.round((0.25 + 0.75 * t) * 255 * alpha);
    }
  }
  octx.putImageData(img, 0, 0);
  const [x1, y1, x2, y2] = dino.crop_bbox_xyxy;
  ctx.save();
  ctx.drawImage(off, x1, y1, x2 - x1, y2 - y1);
  ctx.strokeStyle = 'rgba(167, 139, 250, 0.8)';
  ctx.setLineDash([4, 3]);
  ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
  ctx.restore();
}

async function mountVideoStudio(host, config) {
  if (!host) return;
  if (host._stop) host._stop();
  const token = host._render = Symbol();
  host._redraw = null;

  if (!config.prediction) {
    host.innerHTML = '<div class="panel pad">No prediction data available for this action.</div>';
    return;
  }

  let telemetry = config.telemetry || null;
  if (config.telemetryUrl) {
    if (appState.telemetryCache.has(config.telemetryUrl)) {
      telemetry = appState.telemetryCache.get(config.telemetryUrl);
    } else {
      host.innerHTML = '<div class="panel pad">Loading synchronized Front + Side pre-contact video telemetry…</div>';
      try {
        telemetry = await fetchJson(config.telemetryUrl);
        appState.telemetryCache.set(config.telemetryUrl, telemetry);
      } catch (_) {
        telemetry = null;
      }
    }
  }

  if (token !== host._render) return;
  const horizonPred = !config.allowReview && config.horizonMs ? telemetry?.horizon_predictions?.[String(config.horizonMs)] : null;
  const pred = horizonPred ? { ...config.prediction, ...horizonPred } : config.prediction;

  const graded = isGraded(pred);
  const finalView = !config.allowReview && !config.horizonMs;
  const history = finalView && telemetry?.player_comparison;
  const replay = finalView && telemetry?.replay_candidates;
  const impact = finalView && telemetry?.impact_observation;
  const personal = finalView && pred.player_forecast;
  const score = personal ? personal.technique_score : pred.good_vs_bad_score;
  const {frames, timeline, preLast, selectedStep} = forecastWindow(telemetry, pred, config.horizonMs);
  const legacy = telemetry && !telemetry.extractor_version;


  const attrHtml = Object.entries(pred.technique_attributes || {}).map(([name, dist]) => `
    <div class="attr-row">
      <span>${esc(formatAttributeLabel(name))}</span>
      <div class="bar-track" title="Good ${pct(dist.good)} · Acceptable ${pct(dist.acceptable)} · Poor ${pct(dist.poor)}">
        <div class="bar-good" style="width:${(100 * dist.good).toFixed(1)}%"></div>
        <div class="bar-acc" style="width:${(100 * dist.acceptable).toFixed(1)}%"></div>
        <div class="bar-poor" style="width:${(100 * dist.poor).toFixed(1)}%"></div>
      </div>
      <span class="mono num">${pct(dist.good)} good</span>
    </div>
  `).join('');

  const neighborsHtml = (pred.neighbors || []).map((n) =>
    `<li><span class="mono">${esc(n.action_id)}</span> (${esc(n.player_id)}) · ${esc(n.shot_type)} · tech=${esc(n.technique_label)} · cos=${fmt(n.cosine, 3)}</li>`
  ).join('') || '<li>No comparable training references available.</li>';

  const iq = (pred.input_quality && Object.keys(pred.input_quality).length)
    ? pred.input_quality
    : (config.horizonMs ? {} : telemetry?.input_quality || {});
  const hasFront = frames.some((f) => f.front?.present);
  const hasSide = frames.some((f) => f.side?.present);

  const preFrames = frames.slice(0, selectedStep + 1);
  const poseSamples = preFrames
    .map((f) => (f.side?.present && f.side?.pose?.valid ? f.side.pose : f.front?.present && f.front?.pose?.valid ? f.front.pose : null))
    .filter(Boolean);
  const batSamples = preFrames
    .map((f) => (f.side?.present && f.side?.bat?.state === 'detected' ? f.side.bat : f.front?.present && f.front?.bat?.state === 'detected' ? f.front.bat : null))
    .filter(Boolean);
  const headPeak = poseSamples.length ? Math.max(...poseSamples.map((p) => Number(p.head_displacement || 0))) : null;
  const stridePeak = poseSamples.length ? Math.max(...poseSamples.map((p) => Number(p.stride_span || 0))) : null;
  const balanceAbs = poseSamples.length ? Math.max(...poseSamples.map((p) => Math.abs(Number(p.balance_offset || 0)))) : null;
  const wristPeak = poseSamples.length ? Math.max(...poseSamples.map((p) => Math.max(Number(p.wrist_speed_l || 0), Number(p.wrist_speed_r || 0)))) : null;
  const coilMean = poseSamples.length ? poseSamples.reduce((acc, p) => acc + Math.abs(Number(p.shoulder_hip_cos || 0)), 0) / poseSamples.length : null;
  const latestBatAngle = batSamples.length && batSamples[batSamples.length - 1].angle_deg != null ? `${fmt(batSamples[batSamples.length - 1].angle_deg, 1)}°` : '—';
  const contactSummary = config.contactMs != null
    ? `${Math.round(Number(config.contactMs))} ms (${config.contactSource === 'auto_estimated' ? 'auto-detected from swing' : 'timestamped'})`
    : 'Time unavailable';

  const rightPanelHtml = config.allowReview ? `
      <article class="panel">
        <header>
          <div>
            <h2>Post-Action Coach Review &amp; Ground Truth</h2>
            <p>Compare pre-contact forecast against coach rubric and record versioned corrections</p>
          </div>
        </header>
        <div class="pad">
          ${config.truth ? `<div class="pill-row" style="margin:0 0 12px">
            <span class="kv-pill"><strong>Coach Technique:</strong> ${esc(techLabel(config.truth.technique))}</span>
            <span class="kv-pill"><strong>Actual Contact:</strong> ${esc(config.truth.contact)}</span>
            <span class="kv-pill"><strong>Shot:</strong> ${esc(config.truth.shot_type)}</span>
            <span class="kv-pill"><strong>Outcome:</strong> ${esc(config.truth.outcome)}</span>
          </div>
          ${config.truth.rationale ? `<p class="muted-note" style="margin-bottom:12px">“${esc(config.truth.rationale)}”</p>` : ''}` : ''}

          <form class="review-form" data-el="review-form">
            <label>Technique grade
              <select name="technique_overall">
                <option value="unknown">Unknown</option>
                <option value="2"${config.truth?.technique === 2 ? ' selected' : ''}>2 — Good</option>
                <option value="1"${config.truth?.technique === 1 ? ' selected' : ''}>1 — Acceptable</option>
                <option value="0"${config.truth?.technique === 0 ? ' selected' : ''}>0 — Poor</option>
              </select>
            </label>
            <label>Observed contact
              <select name="contact_class">
                ${['clean', 'edge', 'miscued', 'miss', 'unknown'].map((c) => `<option value="${c}"${(config.truth?.contact || 'unknown') === c ? ' selected' : ''}>${esc(c.charAt(0).toUpperCase() + c.slice(1))}</option>`).join('')}
              </select>
            </label>
            <label>Shot type
              <select name="shot_type">
                ${[
                  ['unknown', 'Unknown'],
                  ['cover_drive', 'Cover Drive'],
                  ['straight_drive', 'Straight Drive'],
                  ['cut', 'Cut'],
                  ['pull', 'Pull'],
                  ['defensive', 'Defensive'],
                  ['flick', 'Flick'],
                  ['other', 'Other'],
                ].map(([val, lbl]) => `<option value="${val}"${(config.truth?.shot_type || 'unknown') === val ? ' selected' : ''}>${esc(lbl)}</option>`).join('')}
              </select>
            </label>
            <label>Reviewer ID
              <input name="reviewer_id" value="coach_01" required>
            </label>
            <label class="full">Coaching rationale (saved to versioned review audit log; never auto-retrains model)
              <input name="rationale" required placeholder="e.g. Head stayed still over off stump; slight late stride.">
            </label>
            <div class="full" style="display:flex;align-items:center;gap:10px">
              <button type="submit" class="btn primary">Save Versioned Coach Review</button>
              <span class="mono muted-note" data-el="review-status"></span>
            </div>
          </form>
        </div>
      </article>` : `
      <article class="panel">
        <header>
          <div>
            <h2>Pre-impact movement</h2>
            <p>Measurements from visible frames through the selected time</p>
          </div>
        </header>
        <div class="pad">
          <div class="bio-summary-grid">
            <div class="bio-metric">
              <div class="k">Head Stability (Peak Drift)</div>
              <div class="v mono">${fmt(headPeak, 2)}</div>
              <div class="s">${headPeak == null ? 'Pose unavailable' : 'Peak movement relative to body scale'}</div>
            </div>
            <div class="bio-metric">
              <div class="k">Footwork &amp; Stride Span</div>
              <div class="v mono">${fmt(stridePeak, 2)}</div>
              <div class="s">${stridePeak == null ? 'Pose unavailable' : 'Maximum distance between feet, normalized'}</div>
            </div>
            <div class="bio-metric">
              <div class="k">Lateral Balance Offset</div>
              <div class="v mono">${fmt(balanceAbs, 2)}</div>
              <div class="s">${balanceAbs == null ? 'Pose unavailable' : 'Largest absolute lateral displacement'}</div>
            </div>
            <div class="bio-metric">
              <div class="k">Wrist Speed / Bat Angle</div>
              <div class="v mono">${fmt(wristPeak, 1)} · ${esc(latestBatAngle)}</div>
              <div class="s">Shoulder-hip coil: ${fmt(coilMean, 2)}</div>
            </div>
          </div>
          <div class="pill-row" style="margin-top:12px">
            <span class="kv-pill"><strong>Contact Cutoff:</strong> ${esc(contactSummary)}</span>
            <span class="kv-pill"><strong>Frames Analyzed:</strong> ${preFrames.length} pre-contact step(s)</span>
          </div>
        </div>
      </article>`;

  host.innerHTML = `<div class="studio-shell">
    <div class="result-tools" role="group" aria-label="Prediction time">
      ${config.allowReview ? `<b>Saved forecast · ${esc(config.horizonMs)} ms</b>` : `
      <b>Batting analysis</b>
      ${['', '500','300','200','100'].filter(h => !h || telemetry?.horizon_predictions?.[h]).map(h =>
        `<button type="button" class="btn secondary ${String(config.horizonMs || '')===h?'selected':''}" data-forecast="${h}" aria-pressed="${String(config.horizonMs || '')===h}">${h?h+' ms':'Final result'}</button>`).join('')}
      `}
      <button class="btn secondary" data-export>Export JSON</button>
    </div>
    <section class="verdict-hero">
      <div class="verdict-main">
        <p>${esc(config.title)}</p>
        <h2 class="shot-call ${shotResult(pred) || ''}">${executionGradeLabel(pred)}</h2>
        ${personal ? "Based on this batter’s reviewed swings" : verdictBadge(pred.shot_verdict)}
        <p>${telemetry?.backend === 'mock' ? 'Synthetic model · Demo only' : telemetry?.backend === 'real' ? 'Real footage model' : 'Saved result'} · ${telemetry?.enable_dino ? 'Visual branch on' : 'Visual branch off'}</p>
        <p>${fmt(pred.prediction_time_ms,1)} ms into clip · ${fmt(pred.effective_lead_time_ms ?? pred.estimated_time_to_contact_ms,1)} ms before impact</p>
      </div>
      ${graded ? `<div class="verdict-box">
        <div class="k">${personal ? "Personal" : "Execution grade probabilities"} (0–2)</div>
        <div class="v mono">${pred.technique ? `P ${pct(pred.technique.poor)} · A ${pct(pred.technique.acceptable)} · G ${pct(pred.technique.good)}` : pct(score)}</div>
        <div class="s">${personal ? esc(personal.clean_count)+" of 5 similar reviewed swings had clean contact." : `Expected grade E[y] = ${fmt(pred.expected_grade ?? (pred.technique ? pred.technique.acceptable + 2 * pred.technique.good : 2 * score), 2)} / 2.00 · Acceptable kept as its own class.`}</div>
      </div>
      ${[['Contact forecast',pred.contact],['Shot forecast',pred.shot_type]].map(([label,dist]) => {
        const sorted = Object.entries(dist || {}).sort((a,b)=>b[1]-a[1]);
        const call = forecastName(dist);
        const legacyContact = label==='Contact forecast' && (telemetry?.backend==='real' || config.truth?.rationale?.includes('auto_sam3d')) && !telemetry?.contact_supervised;
        const reference = label==='Shot forecast' && config.allowReview && config.truth?.shot_type;
        const alternatives = sorted.slice(0,2).map(([name,p])=>esc(formatShotLabel(name))+' '+pct(p)).join(' · ');
        return `<div class="verdict-box"><div class="k">${label}</div>
          <div class="v">${legacyContact ? 'Unverified' : call ? esc(call)+' · '+pct(sorted[0][1]) : 'Uncertain'}</div>
          <div class="s">${legacyContact ? "Pilot labels inferred contact from technique." : !call ? alternatives || "Unavailable" : ""}</div>
          ${reference ? `<div class="s">Dataset label · <strong>${esc(formatShotLabel(reference))}</strong></div>` : ''}
          <details class="s"><summary>Model estimates</summary>${sorted.map(([name,p])=>`<div>${esc(name.replaceAll('_',' '))} · ${pct(p)}</div>`).join('')}</details></div>`;
      }).join('')}` : `<div class="verdict-box hold"><strong>Forecast withheld</strong><p>${esc(pred.status_reason || 'There is too little reliable evidence for a grade.')}</p>
      ${pred.shot_verdict==='OUT_OF_DISTRIBUTION'?'This movement differs from the training examples.':'Try a stable angle that keeps the whole batter in frame.'}</div>`}
    </section>
    ${graded && finalView ? `<section class="panel player-report">
      <div><h3>Contact on replay</h3><p>${impact?.status==='possible_contact' ? 'Ball direction changed near the bat at '+fmt(impact.timestamp_ms,0)+' ms. Contact is possible.' : 'No reliable contact point visible in the track.'} Strike location and runs are unverified.</p></div>
      ${replay?.length ? `<div><h3>Follow-through alternatives</h3><p>${replay.map(v=>esc(formatShotLabel(v))).join(' or ')}</p><small>Experimental replay only · includes frames after estimated impact</small></div>` : ''}
      <div><h3>${history ? esc(history.player)+' · '+history.count+' prior clips' : 'Personal baseline'}</h3>
        ${history && Object.keys(history.metrics).length ? `<p>Current vs usual median · ${esc(history.view)} view</p>${Object.entries(history.metrics).map(([k,v])=>`<div>${esc(formatShotLabel(k))} <b>${fmt(v.current,2)} vs ${fmt(v.usual,2)}</b></div>`).join('')}<small>Differences describe style. They do not lower the score.</small>` : '<p>Use the same optional batter ID and camera angle for three distinct earlier clips to compare movement.</p>'}
      </div>
    </section>` : ''}
    <div class="panel support">
      ${[['Pose','pose'],['Bat','bat'],['Ball','ball']].map(([label,key])=>{
        const value = iq[key+'_coverage'];
        return `<div class="support-item"><div class="support-head"><span>${label} coverage</span><strong>${pct(value)}</strong></div>${Number.isFinite(value)?`<meter min="0" max="1" value="${value}" aria-label="${label} coverage"></meter>`:''}</div>`;
      }).join('')}
      ${legacy ? '<p>Archived analysis. Player selection and impact checks may differ from the current version.</p>' : ''}
      ${telemetry?.training_extractor_version && telemetry.training_extractor_version !== telemetry.extractor_version ? '<p>Experimental forecast. This bundle was trained with an earlier feature extractor.</p>' : ''}
      <p>Impact ${esc(contactSummary)} · Training distance ${fmt(pred.ood_distance)} / ${fmt(pred.ood_threshold)} cutoff${iq.sync_warning?' · '+esc(iq.sync_warning):''}</p>
    </div>
    ${frames.length ? `
    <article class="panel">
      <header>
        <div>
          <h2>Swing replay</h2>
          <p>Use the batter box to verify the player. Scrub the clip or click a chart to inspect a frame.</p>
        </div>
        <span class="mono tag" data-el="step-badge">Step —</span>
      </header>
      <div class="toolbar">
        <label class="toggle"><input type="checkbox" data-ctl="showCrop"><i class="toggle-dot" style="background:#9ce84c"></i>Batter box</label>
        <label class="toggle on"><input type="checkbox" data-ctl="showPose" checked><i class="toggle-dot" style="background:#10b981"></i>Pose &amp; mesh</label>
        <label class="toggle on"><input type="checkbox" data-ctl="showBat" checked><i class="toggle-dot" style="background:#f59e0b"></i>Bat angle</label>
        <label class="toggle on"><input type="checkbox" data-ctl="showBall" checked><i class="toggle-dot" style="background:#ef4444"></i>Ball detections</label>
        ${telemetry?.enable_dino ? '<label class="toggle"><input type="checkbox" data-ctl="showDino"><i class="toggle-dot" style="background:#7c3aed"></i>Visual heatmap</label>' : ''}
        <span class="mono" style="margin-left:auto;font-size:0.78rem;color:var(--muted)" data-el="bio-readout"></span>
      </div>
      ${telemetry?.enable_dino ? `<div class="dino-controls">
        <b>${telemetry.backend==='mock'?'Simulated visual features':'DINOv3 · '+esc(telemetry.dino_size || 'Frozen backbone')}</b>
        <label>Opacity <input type="range" data-el="opacity" min="0" max="95" value="55"></label>
        Low <span class="dino-scale"></span> High
        <span data-el="visual-signal"></span>
        <small>Colors show relative patch strength within this frame. Similarity compares this crop with the previous frame. Fusion weight shows the share assigned to visual features. Neither measures technique quality.</small>
      </div>` : ''}
      <div class="dual-stage ${hasFront && hasSide ? '' : 'single'}">
        ${hasFront ? '<div class="cam-card"><canvas data-el="front-canvas"></canvas><span class="cam-tag">FRONT-ON VIEW</span><span class="cam-zone-tag pre" data-el="zone-badge">PRE-CONTACT</span></div>' : ''}
        ${hasSide ? '<div class="cam-card"><canvas data-el="side-canvas"></canvas><span class="cam-tag">SIDE-ON VIEW</span><span class="cam-zone-tag pre" data-el="zone-badge">PRE-CONTACT</span></div>' : ''}
      </div>
      <div class="scrubber-bar">
        <button type="button" class="btn secondary" data-act="play">Play</button>
        <select aria-label="Playback speed" data-el="speed"><option value="0.25">0.25×</option><option value="0.5" selected>0.5×</option><option value="1">1×</option></select>
        <button type="button" class="btn secondary" data-act="prev" aria-label="Previous frame">◀</button>
        <input type="range" min="0" max="${frames.length - 1}" value="${preLast}" data-el="slider" aria-label="Timeline step">
        <button type="button" class="btn secondary" data-act="next" aria-label="Next frame">▶</button>
        <button type="button" class="btn secondary" data-act="jump-pre">Pre-Contact Cutoff</button>
        ${config.frontPlaybackUrl ? `<a class="btn secondary" href="${config.frontPlaybackUrl}" target="_blank" rel="noopener">Front MP4</a>` : ''}
        ${config.sidePlaybackUrl ? `<a class="btn secondary" href="${config.sidePlaybackUrl}" target="_blank" rel="noopener">Side MP4</a>` : ''}
      </div>
    </article>

    <div class="studio-split">
      <article class="panel">
        <header>
          <div>
            <h2>Rolling forecast</h2>
            <p>The dashed line marks the forecast cutoff. Gaps indicate withheld predictions.</p>
          </div>
        </header>
        <div class="pad">
          <canvas class="timeline-canvas" data-el="timeline-canvas"></canvas>
        </div>
      </article>
      <article class="panel">
        <header>
          <div>
            <h2>Movement over time</h2>
            <p>Wrist speed and head movement are scaled to their own peaks.</p>
          </div>
        </header>
        <div class="pad">
          <canvas class="bio-canvas" data-el="bio-canvas"></canvas>
        </div>
      </article>
    </div>` : (config.frontPlaybackUrl || config.sidePlaybackUrl ? `
    <div class="panel pad" style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
      <span class="muted-note">Frame-by-frame pose telemetry unavailable for this view; inspect source video directly:</span>
      ${config.frontPlaybackUrl ? `<a class="btn secondary" href="${config.frontPlaybackUrl}" target="_blank" rel="noopener">Front MP4</a>` : ''}
      ${config.sidePlaybackUrl ? `<a class="btn secondary" href="${config.sidePlaybackUrl}" target="_blank" rel="noopener">Side MP4</a>` : ''}
    </div>` : '')}

    <div class="studio-split">
      <article class="panel">
        <header>
          <div>
            <h2>Technique breakdown</h2>
            <p>General model estimates. Individual stance and movement can vary.</p>
          </div>
        </header>
        <div class="pad">
          ${graded && attrHtml ? '<div class="attr-list">'+attrHtml+'</div>' : '<p>Attribute grades unavailable.</p>'}
          <div class="pill-row">
            <span class="kv-pill">Front: ${esc(iq.front_view || '—')}</span>
            <span class="kv-pill">Side: ${esc(iq.side_view || '—')}</span>
            <span class="kv-pill">Pose cov: ${pct(iq.pose_coverage)}</span>
            <span class="kv-pill">Bat cov: ${pct(iq.bat_coverage)}</span>
            <span class="kv-pill">Ball cov: ${pct(iq.ball_coverage)}</span>
          </div>
          <ul class="cue-list">${(graded ? pred.cues || [] : []).map((c) => `<li>${esc(c)}</li>`).join('')}</ul>
          ${graded && pred.counter_evidence?.length ? `<ul class="cue-list warn">${pred.counter_evidence.map((c) => `<li>${esc(c)}</li>`).join('')}</ul>` : ''}
          <details style="margin-top:12px">
            <summary style="cursor:pointer;font-weight:600;font-size:0.84rem">Nearest comparable training actions (${(pred.neighbors || []).length})</summary>
            <ol class="cue-list">${neighborsHtml}</ol>
            ${config.plotUrl ? `<img class="umap-thumb" src="${esc(config.plotUrl)}" alt="Pre-contact 2D UMAP embedding placement" loading="lazy" onerror="this.style.display='none'">` : ''}
          </details>
        </div>
      </article>

      ${rightPanelHtml}
    </div>
  </div>`;

  host.querySelectorAll('[data-forecast]').forEach(button => {
    button.onclick = () => mountVideoStudio(host, {
      ...config, horizonMs: button.dataset.forecast,
      controls: Object.fromEntries([...host.querySelectorAll('[data-ctl]')].map(el => [el.dataset.ctl, el.checked])),
      opacity: host.querySelector('[data-el="opacity"]')?.value,
      speed: host.querySelector('[data-el="speed"]')?.value,
      prediction: telemetry?.headline_prediction || config.prediction,
    });
  });
  host.querySelector('[data-export]').onclick = () => {
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([JSON.stringify({
      replay: finalView ? {impact, candidates: replay, history} : undefined,
      prediction: pred, contact_ms: config.contactMs ?? telemetry?.contact_ms,
      contact_source: config.contactSource, backend: telemetry?.backend,
      enable_dino: telemetry?.enable_dino, horizons: config.allowReview ? undefined : telemetry?.horizon_predictions
    }, null, 2)], {type:'application/json'}));
    link.download = (pred.action_id || 'pitchlab') + '-forecast.json';
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href),1000);
  };
  const reviewForm = host.querySelector('[data-el="review-form"]');
  reviewForm?.addEventListener('submit', async (e) => {
    e.preventDefault();
    const fd = new FormData(reviewForm);
    const statusEl = host.querySelector('[data-el="review-status"]');
    statusEl.textContent = 'Saving…';
    try {
      const saved = await fetchJson(`/api/actions/${encodeURIComponent(config.actionId)}/review`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          reviewer_id: fd.get('reviewer_id'),
          technique_overall: parseTechScore(fd.get('technique_overall')),
          contact_class: fd.get('contact_class'),
          shot_type: fd.get('shot_type'),
          rationale: fd.get('rationale'),
        }),
      });
      statusEl.textContent = `Saved ${saved.audit_id} (${saved.status})`;
    } catch (error) {
      statusEl.textContent = error.message;
    }
  });

  if (!frames.length) return;

  const q = (el) => host.querySelector(`[data-el="${el}"]`);
  const studio = {
    step: selectedStep,
    showPose: true,
    showBat: true,
    showBall: true,
    showDino: false,
    timer: null,
  };

  const imgCache = frames.map((f) => {
    const entry = { front: null, side: null };
    for (const v of ['front', 'side']) {
      if (f[v]?.frame_image) {
        const img = new Image();
        img.src = apiUrl(f[v].frame_image);
        entry[v] = img;
      }
    }
    return entry;
  });

  const drawCameraView = (viewName, canvas) => {
    if (!canvas) return;
    const f = frames[studio.step];
    const vd = f[viewName];
    const img = imgCache[studio.step][viewName];
    if (!vd?.present || !img || !img.complete || !img.naturalWidth) {
      canvas.getContext('2d').clearRect(0,0,canvas.width,canvas.height);
      return;
    }
    const vw = vd.width || img.naturalWidth;
    const vh = vd.height || img.naturalHeight;
    canvas.width = vw;
    canvas.height = vh;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(img, 0, 0, vw, vh);

    if (studio.showDino && vd.dino) {
      drawDinoOverlay(ctx, vd.dino, Number(q('opacity').value) / 100);
    }

    if (studio.showCrop && vd.batter_bbox_xyxy) {
      const [x1,y1,x2,y2] = vd.batter_bbox_xyxy;
      ctx.save();
      ctx.strokeStyle = '#c6fa86';
      ctx.lineWidth = Math.max(2, vw / 400);
      ctx.strokeRect(x1,y1,x2-x1,y2-y1);
      ctx.restore();
    }
    if (studio.showPose && vd.pose?.valid) {
      if (vd.pose.mesh_polygons?.length) {
        ctx.save();
        ctx.strokeStyle = 'rgba(34, 211, 238, 0.85)';
        ctx.fillStyle = 'rgba(6, 182, 212, 0.14)';
        ctx.lineWidth = Math.max(1.5, vw / 240);
        for (const poly of vd.pose.mesh_polygons) {
          ctx.beginPath();
          poly.forEach(([px, py], i) => (i ? ctx.lineTo(px, py) : ctx.moveTo(px, py)));
          ctx.closePath();
          ctx.fill();
          ctx.stroke();
        }
        ctx.restore();
      }
      const pts = vd.pose.keypoints_2d || {};
      ctx.save();
      ctx.lineCap = 'round';
      for (const [a, b, grp] of SKELETON_EDGES) {
        if (!pts[a] || !pts[b]) continue;
        ctx.strokeStyle = grp === 'arm' ? '#facc15' : grp === 'torso' ? '#38bdf8' : '#10b981';
        ctx.lineWidth = Math.max(2, vw / 160);
        ctx.beginPath(); ctx.moveTo(pts[a][0], pts[a][1]); ctx.lineTo(pts[b][0], pts[b][1]); ctx.stroke();
      }
      for (const [k, [px, py]] of Object.entries(pts)) {
        ctx.fillStyle = k.includes('wrist') || k === 'head' ? '#facc15' : '#ffffff';
        ctx.beginPath(); ctx.arc(px, py, Math.max(2.5, vw / 120), 0, Math.PI * 2); ctx.fill();
      }
      ctx.restore();
    }

    if (studio.showBat && vd.bat?.state === 'detected') {
      ctx.save();
      if (vd.bat.endpoints_px?.length === 2) {
        const [[x1, y1], [x2, y2]] = vd.bat.endpoints_px;
        ctx.strokeStyle = '#f59e0b';
        ctx.lineWidth = Math.max(3, vw / 110);
        ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
      } else if (vd.bat.bbox_xyxy) {
        const [x1, y1, x2, y2] = vd.bat.bbox_xyxy;
        ctx.strokeStyle = '#f59e0b';
        ctx.lineWidth = 2;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      }
      ctx.restore();
    }

    if (studio.showBall) {
      // Discrete observations avoid inventing a path across jumps or lost detections.
      ctx.save();
      ctx.fillStyle = '#fa4444';
      for (let i = 0; i < studio.step; i++) {
        const ball = frames[i][viewName]?.ball;
        if (ball?.state !== 'detected' || !ball.center_px) continue;
        ctx.globalAlpha = 0.22 + 0.68 * (i + 1) / studio.step;
        ctx.beginPath();
        ctx.arc(...ball.center_px, Math.max(2, vw / 230), 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.globalAlpha = 1;
      if (vd.ball?.state === 'detected' && vd.ball.center_px) {
        const [bx, by] = vd.ball.center_px;
        ctx.fillStyle = '#ef4444';
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.arc(bx, by, Math.max(4.5, vw / 70), 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      }
      ctx.restore();
    }
  };

  const drawTimeline = () => {
    const canvas = q('timeline-canvas');
    if (!canvas || !timeline.length) return;
    const w = canvas.clientWidth || 540, h = 180;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = w * dpr; canvas.height = h * dpr;
    const ctx = canvas.getContext('2d');
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const padL = 42, padR = 16, padT = 22, padB = 26;
    const pw = w - padL - padR, ph = h - padT - padB;
    const maxStep = Math.max(frames.length - 1, 1);
    const xAt = (i) => padL + (i / maxStep) * pw;
    const yAt = (v) => padT + ph * (1 - Math.max(0, Math.min(1, v || 0)));

    // Green pre-contact zone vs red post-contact audit zone
    const cutX = xAt(preLast);
    ctx.fillStyle = 'rgba(0, 99, 78, 0.065)';
    ctx.fillRect(padL, padT, cutX - padL, ph);
    if (cutX < w - padR) {
      ctx.fillStyle = 'rgba(194, 65, 12, 0.08)';
      ctx.fillRect(cutX, padT, w - padR - cutX, ph);
    }

    // Horizontal percentage gridlines
    ctx.font = '10px ui-monospace, monospace';
    for (const [val, lbl] of [[0, '0%'], [0.5, '50%'], [1, '100%']]) {
      const gy = yAt(val);
      ctx.save();
      ctx.strokeStyle = val === 0.5 ? 'rgba(15, 41, 36, 0.18)' : 'rgba(15, 41, 36, 0.08)';
      if (val === 0.5) ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(w - padR, gy); ctx.stroke();
      ctx.restore();
      ctx.fillStyle = '#546a67';
      ctx.textAlign = 'right';
      ctx.fillText(lbl, padL - 6, gy + 3);
    }
    ctx.textAlign = 'left';

    ctx.strokeStyle = 'rgba(194, 65, 12, 0.72)';
    ctx.lineWidth = 1.4;
    ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(cutX, padT); ctx.lineTo(cutX, h - padB); ctx.stroke();
    ctx.setLineDash([]);

    const plot = (vals, color) => {
      ctx.strokeStyle = color; ctx.lineWidth = 2.3; ctx.lineJoin = 'round'; ctx.beginPath();
      let connected = false;
      vals.forEach((v,i) => {
        if (!isGraded(timeline[i]) || !Number.isFinite(v)) { connected = false; return; }
        if (connected) ctx.lineTo(xAt(i), yAt(v)); else ctx.moveTo(xAt(i), yAt(v));
        connected = true;
      });
      ctx.stroke();
      const curV = vals[studio.step];
      if (isGraded(timeline[studio.step]) && Number.isFinite(curV)) {
        ctx.fillStyle = color;
        ctx.beginPath(); ctx.arc(xAt(studio.step), yAt(curV), 4, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.5; ctx.stroke();
      }
    };
    plot(timeline.map((t) => t.technique?.good), '#00634e');
    plot(timeline.map((t) => t.technique?.acceptable), '#0891b2');
    plot(timeline.map((t) => t.technique?.poor), '#c2410c');

    // Active playhead
    const curX = xAt(studio.step);
    ctx.strokeStyle = '#0f2924'; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(curX, padT); ctx.lineTo(curX, h - padB); ctx.stroke();

    ctx.font = '10px ui-monospace, monospace';
    ctx.fillStyle = '#00634e'; ctx.fillText('■ Good', padL, 13);
    ctx.fillStyle = '#0891b2'; ctx.fillText('■ Acceptable', padL + 61, 13);
    ctx.fillStyle = '#c2410c'; ctx.fillText('■ Poor', padL + 155, 13);
    ctx.fillStyle = '#546a67';
    ctx.fillText(fmt(frames[0]?.timestamp_ms,0)+' ms', padL, h - 8);
    ctx.textAlign = 'right';
    ctx.fillText(`Cutoff ${fmt(frames[preLast]?.timestamp_ms, 0)} ms`, Math.max(padL + 110, cutX - 4), h - 8);
    ctx.textAlign = 'left';
  };

  const drawBio = () => {
    const canvas = q('bio-canvas');
    if (!canvas || !frames.length) return;
    const w = canvas.clientWidth || 420, h = 155;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = w * dpr; canvas.height = h * dpr;
    const ctx = canvas.getContext('2d');
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const padL = 36, padR = 14, padT = 20, padB = 24;
    const pw = w - padL - padR, ph = h - padT - padB;
    const n = Math.max(frames.length - 1, 1);
    const xAt = (i) => padL + (i / n) * pw;

    const cutX = xAt(preLast);
    ctx.fillStyle = 'rgba(0, 99, 78, 0.05)';
    ctx.fillRect(padL, padT, cutX - padL, ph);
    if (cutX < w - padR) {
      ctx.fillStyle = 'rgba(194, 65, 12, 0.07)';
      ctx.fillRect(cutX, padT, w - padR - cutX, ph);
    }
    ctx.strokeStyle = 'rgba(15, 41, 36, 0.08)';
    for (const frac of [0, 0.5, 1]) {
      const gy = padT + ph * (1 - frac);
      ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(w - padR, gy); ctx.stroke();
    }
    ctx.save();
    ctx.strokeStyle = 'rgba(194, 65, 12, 0.65)';
    ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(cutX, padT); ctx.lineTo(cutX, h - padB); ctx.stroke();
    ctx.restore();

    const pick = (fn) => frames.map(f => {
      const view = f.side?.pose?.valid ? f.side : f.front;
      return view?.pose?.valid ? fn(view) : null;
    });
    const headDisp = pick((v) => v?.pose?.head_displacement);
    const wristSpd = pick((v) => Math.max(v?.pose?.wrist_speed_l ?? 0, v?.pose?.wrist_speed_r ?? 0));
    const maxW = Math.max(0.001, ...wristSpd);
    const maxH = Math.max(0.001, ...headDisp);

    const plotNorm = (vals, maxV, color) => {
      ctx.strokeStyle = color; ctx.lineWidth = 2.1; ctx.lineJoin = 'round'; ctx.beginPath();
      vals.forEach((v, i) => {
        if (v == null) return;
        const y = padT + ph * (1 - Math.min(1, v / maxV));
        if (i === 0 || vals[i-1] == null) ctx.moveTo(xAt(i), y); else ctx.lineTo(xAt(i), y);
      });
      ctx.stroke();
      const curV = vals[studio.step];
      if (curV != null) {
        const cy = padT + ph * (1 - Math.min(1, curV / maxV));
        ctx.fillStyle = color;
        ctx.beginPath(); ctx.arc(xAt(studio.step), cy, 3.8, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.4; ctx.stroke();
      }
    };
    plotNorm(wristSpd, maxW, '#7c3aed');
    plotNorm(headDisp, maxH, '#d97706');

    const cx = xAt(studio.step);
    ctx.strokeStyle = '#0f2924'; ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(cx, padT); ctx.lineTo(cx, h - padB); ctx.stroke();

    ctx.font = '10px ui-monospace, monospace';
    ctx.fillStyle = '#7c3aed'; ctx.fillText(w < 375 ? '■ Wrist speed' : `■ Wrist speed (peak ${maxW.toFixed(1)})`, padL, 12);
    ctx.fillStyle = '#d97706'; ctx.fillText(w < 375 ? '■ Head drift' : `■ Head drift (max ${maxH.toFixed(2)})`, padL + (w < 375 ? 112 : 175), 12);
    ctx.fillStyle = '#546a67';
    ctx.fillText(fmt(frames[0]?.timestamp_ms, 0) + ' ms', padL, h - 7);
    ctx.textAlign = 'right';
    ctx.fillText(fmt(frames[frames.length - 1]?.timestamp_ms, 0) + ' ms', w - padR, h - 7);
    ctx.textAlign = 'left';
  };

  const syncStudio = () => {
    if (host._render !== token) return;
    const f = frames[studio.step];
    if (q('visual-signal')) {
      const weights = timeline[studio.step]?.modality_weights || {};
      const readings = ['front','side'].filter(v => f[v]?.dino).map(v => {
        const d = f[v].dino;
        return [v, d.region === 'full_frame' ? 'full frame' : '', d.grid_hw.join('×'),
          'similarity '+fmt(d.previous_cosine), telemetry.fusion_mode === 'gated' ?
            'weight '+pct(weights[v+'_dino']) : ''].filter(Boolean).join(' · ');
      });
      q('visual-signal').textContent = readings.join(' / ') || 'Visual features unavailable';
    }
    q('slider').value = String(studio.step);
    const zone = f.is_pre_contact ? 'PRE-CONTACT' : 'POST-CONTACT (AUDIT ONLY)';
    q('step-badge').textContent = `Step ${studio.step + 1}/${frames.length} · ${fmt(f.timestamp_ms, 0)} ms · ${zone}`;
    host.querySelectorAll('[data-el="zone-badge"]').forEach((badge) => {
      badge.textContent = f.is_pre_contact ? 'PRE-CONTACT' : 'POST-CONTACT · AUDIT';
      badge.className = `cam-zone-tag ${f.is_pre_contact ? 'pre' : 'post'}`;
    });
    const refView = f.side?.present ? f.side : f.front;
    const batAng = refView?.bat?.state === 'detected' && refView?.bat?.angle_deg != null ? `${refView.bat.angle_deg}°` : 'occluded';
    const ttc = refView?.ball?.state === 'detected' && refView.ball.ttc_proxy_ms != null ? `${refView.ball.ttc_proxy_ms}ms` : 'n/a';
    q('bio-readout').textContent = `Head drift: ${fmt(refView?.pose?.head_displacement, 2)} · Stride: ${fmt(refView?.pose?.stride_span, 2)} · Bat: ${batAng} · Ball: ${refView?.ball?.state || "unavailable"} · TTC: ${ttc}`;
    drawCameraView('front', q('front-canvas'));
    drawCameraView('side', q('side-canvas'));
    drawTimeline();
    drawBio();
  };

  imgCache.forEach((pair) => {
    if (pair.front) pair.front.onload = syncStudio;
    if (pair.side) pair.side.onload = syncStudio;
  });

  const stopPlay = () => {
    if (studio.timer) { clearTimeout(studio.timer); studio.timer = null; }
    const btn = host.querySelector('[data-act="play"]');
    if (btn) btn.textContent = 'Play';
  };
  host._stop = stopPlay;
  host._redraw = syncStudio;

  if (config.opacity && q('opacity')) q('opacity').value = config.opacity;
  if (config.speed) q('speed').value = config.speed;
  host.querySelectorAll('[data-ctl]').forEach((input) => {
    input.checked = config.controls?.[input.dataset.ctl] ?? input.checked;
    studio[input.dataset.ctl] = input.checked;
    input.closest('.toggle')?.classList.toggle('on', input.checked);
    input.addEventListener('input', () => {
      studio[input.dataset.ctl] = input.checked;
      input.closest('.toggle')?.classList.toggle('on', input.checked);
      syncStudio();
    });
  });

  q('opacity')?.addEventListener('input', () => {
    const control = host.querySelector('[data-ctl="showDino"]');
    if (!control.checked) control.click();
    else syncStudio();
  });
  q('slider').addEventListener('input', (e) => { studio.step = Number(e.target.value); syncStudio(); });
  host.querySelector('[data-act="prev"]').addEventListener('click', () => {
    studio.step = (studio.step - 1 + frames.length) % frames.length; syncStudio();
  });
  host.querySelector('[data-act="next"]').addEventListener('click', () => {
    studio.step = (studio.step + 1) % frames.length; syncStudio();
  });
  host.querySelector('[data-act="jump-pre"]').addEventListener('click', () => {
    studio.step = preLast; syncStudio();
  });
  host.querySelector('[data-act="play"]').addEventListener('click', (e) => {
    if (studio.timer) { stopPlay(); return; }
    if (studio.step >= preLast) { studio.step = 0; syncStudio(); }
    e.target.textContent = 'Pause';
    const advance = () => {
      if (studio.step >= preLast) { stopPlay(); return; }
      const next = studio.step + 1;
      const delay = next ? frames[next].timestamp_ms - frames[studio.step].timestamp_ms : 200;
      studio.timer = setTimeout(() => {
        studio.step = next;
        syncStudio();
        advance();
      }, Math.max(10, delay / Number(q('speed').value)));
    };
    advance();
  });

  for (const chart of ['timeline-canvas','bio-canvas']) q(chart)?.addEventListener('click', (e) => {
    const rect = e.target.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left - 42) / Math.max(rect.width - 58, 1)));
    studio.step = Math.round(frac * (frames.length - 1));
    syncStudio();
  });

  syncStudio();
}

/* ---------------- Upload & Saved Jobs ---------------- */

function updateUploadButton() {
  const selected = Boolean(appState.frontFile || appState.sideFile);
  $('analyze-submit').disabled = appState.busy || !selected || appState.runtime.ready === false;
  if (selected && appState.runtime.ready === false) $('upload-status').textContent = 'Analysis requires a configured model bundle.';
}

function bindDropzone(zoneId, inputId, labelId, key) {
  const zone = $(zoneId);
  const input = $(inputId);
  const pick = (file) => {
    if (!file || appState.busy) return;
    if (!/\.(mp4|mov|avi|mkv|webm)$/i.test(file.name) || !file.size || file.size > 200 * 1024 * 1024) {
      $('upload-status').textContent = 'Choose a nonempty MP4/MOV/AVI/MKV/WebM clip under 200 MiB.';
      return;
    }
    const view = key === 'sideFile' ? 'side' : 'front';
    releasePreview(view);
    const video = $(view+'-preview');
    video.src = URL.createObjectURL(file);
    video.hidden = false;
    video.nextElementSibling.hidden = false;
    appState[key] = file;
    $(labelId).textContent = file.name;
    zone.classList.add('has-file');
    updateUploadButton();
  };
  input.addEventListener('change', (e) => pick(e.target.files[0]));
  zone.addEventListener('dragover', (e) => { e.preventDefault(); zone.classList.add('dragging'); });
  for (const name of ['dragleave','drop']) zone.addEventListener(name, () => zone.classList.remove('dragging'));
  zone.addEventListener('drop', (e) => { e.preventDefault(); pick(e.dataTransfer.files[0]); });
}

async function loadSavedJobs() {
  try {
    appState.uploads = await fetchJson('/api/uploads');
    $('saved-jobs-count').textContent = appState.uploads.length;
    $('saved-jobs-rows').innerHTML = appState.uploads.map(job => {
      const view = job.has_side ? 'side' : 'front';
      const thumb = job.status === 'complete' ?
        `<img loading="lazy" alt="" src="${esc(apiUrl('/api/jobs/'+job.id+'/frames/'+view+'/000.jpg'))}">` :
        '<i class="thumb">'+icon('camera')+'</i>';
      return `<button type="button" class="job" data-job-id="${esc(job.id)}">
        ${thumb}<span><b>${esc(job.name || job.action_id)}</b><small>${job.has_front && job.has_side ? 'Dual view' : job.has_side ? 'Side view' : 'Front view'}${isGraded(job) ? ' · Score '+pct(job.player_forecast?.technique_score ?? job.good_vs_bad_score) : ''}</small></span>
        ${job.status === 'complete' ? `<span class="badge ${shotResult(job)==='bad'?'poor':shotResult(job)||'none'}">${shotLabel(job)}</span>` : '<small>'+esc(job.status)+'</small>'}
      </button>`;
    }).join('') || '<p class="muted-note">Your saved clips will appear here. Open the sample above to explore a replay.</p>';
    $('saved-jobs-rows').querySelectorAll('img').forEach(img => { img.onerror = () => { img.hidden = true; }; });
  } catch (err) { $('saved-jobs-rows').textContent = err.message; }
}
async function openJob(jobId) {
  try {
    const job = await fetchJson(`/api/jobs/${jobId}`);
    if (job.status !== 'complete') {
      $('upload-status').textContent = job.status === 'failed' ? `Failed: ${job.error}` : (job.progress?.stage || 'Running…');
      return;
    }
    $('upload-status').textContent = shotLabel(job.prediction) + ' · ' + (job.name || job.action_id);
    await showResult({
      actionId: job.action_id,
      title: `${job.name || job.action_id} (${job.has_front && job.has_side ? 'Front + Side' : 'Single View'})`,
      prediction: job.prediction,
      truth: null,
      allowReview: false,
      contactMs: job.contact_ms,
      contactSource: job.contact_source,
      telemetryUrl: job.telemetry_url ? apiUrl(job.telemetry_url) : null,
      plotUrl: job.plot_url ? apiUrl(job.plot_url) : null,
      frontPlaybackUrl: job.has_front ? apiUrl(`/api/jobs/${jobId}/playback/front`) : null,
      sidePlaybackUrl: job.has_side ? apiUrl(`/api/jobs/${jobId}/playback/side`) : null,
    });
  } catch (err) {
    $('upload-status').textContent = err.message;
  }
}

/* ---------------- Manual Annotation Studio ---------------- */

function annotationManifestQuery() {
  const mp = appState.annotate.manifestParam.trim();
  return mp ? `?manifest=${encodeURIComponent(mp)}` : '';
}

function getAnnotationVideos() {
  const front = $('ann-video-front');
  const side = $('ann-video-side');
  const hasFront = Boolean(appState.annotate.activePlayback?.front);
  const hasSide = Boolean(appState.annotate.activePlayback?.side);
  const primary = hasFront ? front : hasSide ? side : null;
  const secondary = hasFront && hasSide ? side : null;
  return { front, side, hasFront, hasSide, primary, secondary };
}

function pauseAnnotationVideos() {
  const front = $('ann-video-front');
  const side = $('ann-video-side');
  if (front && !front.paused) front.pause();
  if (side && !side.paused) side.pause();
  const playBtn = $('ann-play-btn');
  if (playBtn) playBtn.textContent = 'Play';
}

function getCurrentAnnotationTimeMs() {
  const { front, side, hasFront, hasSide } = getAnnotationVideos();
  if (hasFront && front) return Math.max(0, front.currentTime * 1000);
  if (hasSide && side) return Math.max(0, side.currentTime * 1000 + appState.annotate.offsetMs);
  return 0;
}

function getAnnotationDurationMs() {
  const { front, side, hasFront, hasSide } = getAnnotationVideos();
  const durations = [];
  if (hasFront && front && Number.isFinite(front.duration) && front.duration > 0) {
    durations.push(front.duration * 1000);
  }
  if (hasSide && side && Number.isFinite(side.duration) && side.duration > 0) {
    durations.push(side.duration * 1000 + Math.max(0, appState.annotate.offsetMs));
  }
  return durations.length ? Math.max(...durations) : 0;
}

function seekAnnotationMs(targetMs) {
  const { front, side, hasFront, hasSide } = getAnnotationVideos();
  const dur = getAnnotationDurationMs();
  const clamped = dur > 0 ? Math.max(0, Math.min(dur, targetMs)) : Math.max(0, targetMs);
  appState.annotate.syncing = true;
  if (hasFront && front) {
    const fSec = clamped / 1000;
    front.currentTime = Number.isFinite(front.duration) && front.duration > 0 ? Math.min(front.duration, fSec) : fSec;
  }
  if (hasSide && side) {
    const sSec = Math.max(0, (clamped - appState.annotate.offsetMs) / 1000);
    side.currentTime = Number.isFinite(side.duration) && side.duration > 0 ? Math.min(side.duration, sSec) : sSec;
  }
  appState.annotate.syncing = false;
  updateAnnotationReadout();
}

function updateAnnotationReadout() {
  const nowMs = getCurrentAnnotationTimeMs();
  const durMs = getAnnotationDurationMs();
  const readout = $('ann-time-readout');
  if (readout) {
    readout.textContent = `${Math.round(nowMs)} ms / ${Math.round(durMs)} ms`;
  }
  const scrubber = $('ann-scrubber');
  if (scrubber) {
    scrubber.max = String(Math.max(100, Math.round(durMs || 1000)));
    scrubber.value = String(Math.round(nowMs));
  }
}

function toggleAnnotationPlay() {
  const { front, side, hasFront, hasSide, primary } = getAnnotationVideos();
  if (!primary) return;
  const playBtn = $('ann-play-btn');
  if (primary.paused) {
    if (hasFront && front) {
      front.playbackRate = appState.annotate.playbackRate;
      front.play().catch(() => {});
    }
    if (hasSide && side) {
      side.playbackRate = appState.annotate.playbackRate;
      const targetSide = Math.max(0, (getCurrentAnnotationTimeMs() - appState.annotate.offsetMs) / 1000);
      if (Math.abs(side.currentTime - targetSide) > 0.05) {
        side.currentTime = Number.isFinite(side.duration) && side.duration > 0 ? Math.min(side.duration, targetSide) : targetSide;
      }
      side.play().catch(() => {});
    }
    if (playBtn) playBtn.textContent = 'Pause';
  } else {
    pauseAnnotationVideos();
  }
}

function stepAnnotationFrame(direction) {
  pauseAnnotationVideos();
  const nowMs = getCurrentAnnotationTimeMs();
  seekAnnotationMs(nowMs + direction * appState.annotate.frameStepMs);
}

function setAnnotationSpeed(rate) {
  appState.annotate.playbackRate = rate;
  const { front, side } = getAnnotationVideos();
  if (front) front.playbackRate = rate;
  if (side) side.playbackRate = rate;
  document.querySelectorAll('#ann-speed-controls [data-speed]').forEach((btn) => {
    btn.classList.toggle('active', Number(btn.dataset.speed) === rate);
  });
}

function renderAnnotationProgress() {
  const c = appState.annotate.counts || { total: 0, approved: 0, pending: 0, unreviewed: 0 };
  const drafts = filterAnnotationQueue(appState.annotate.items, 'draft').length;
  const reviewed = Math.max(0, c.approved - drafts);
  const pctDone = c.total > 0 ? Math.round((100 * reviewed) / c.total) : 0;
  if ($('ann-progress-text')) {
    $('ann-progress-text').textContent = `${reviewed} / ${c.total} clips approved (${pctDone}%)`;
  }
  if ($('ann-progress-detail')) {
    $('ann-progress-detail').textContent = `AI drafts: ${drafts} · Pending: ${c.pending} · Unreviewed: ${c.unreviewed} · Manifest: ${appState.annotate.manifestDisplay || 'default'}`;
  }
  if ($('ann-progress-bar')) {
    $('ann-progress-bar').value = pctDone;
  }
}

function renderAnnotationQueue() {
  renderAnnotationProgress();
  const filtered = filterAnnotationQueue(
    appState.annotate.items,
    appState.annotate.filter,
    appState.annotate.search,
  );
  if ($('ann-queue-count')) {
    $('ann-queue-count').textContent = `Showing ${filtered.length} of ${appState.annotate.items.length} clips`;
  }
  const listEl = $('ann-queue-list');
  if (!listEl) return;
  if (!filtered.length) {
    listEl.innerHTML = '<div class="pad muted-note">No clips match the selected filter.</div>';
    return;
  }
  listEl.innerHTML = filtered.map((item) => {
    const active = item.action_id === appState.annotate.activeActionId;
    const status = queueStatus(item);
    const statusClass = status === 'approved' || status === 'adjudicated'
      ? 'good'
      : item.review_status === 'rejected'
        ? 'poor'
        : 'acceptable';
    const views = `${item.has_front ? 'F' : ''}${item.has_front && item.has_side ? '+' : ''}${item.has_side ? 'S' : ''}`;
    const contactText = item.contact_ms != null ? `tc=${Math.round(item.contact_ms)}ms` : 'tc=unset';
    return `<button type="button" class="ann-queue-item${active ? ' active' : ''}" data-ann-action-id="${esc(item.action_id)}" role="option" aria-selected="${active}">
      <div class="ann-queue-top">
        <strong class="mono">${esc(item.action_id)}</strong>
        <span class="badge ${statusClass}">${esc(status === 'draft' ? 'AI draft' : status)}</span>
      </div>
      <div class="ann-queue-meta">
        <span>${esc(item.player_id)} · ${esc(views)}</span>
        <span class="mono">${esc(contactText)}</span>
      </div>
      <div class="ann-queue-meta">
        <span>Tech: ${esc(techLabel(item.labels?.technique_overall))} · ${esc(item.labels?.contact_class || 'unknown')}</span>
        <span>${esc((item.labels?.shot_type || 'other').replace(/_/g, ' '))}</span>
      </div>
    </button>`;
  }).join('');
}

function renderAnnotationEvents() {
  const grid = $('ann-events-grid');
  if (!grid) return;
  const evs = appState.annotate.events || {};
  grid.innerHTML = ANNOTATION_EVENTS.map((ev) => {
    const ts = evs[ev.key];
    const marked = ts != null && Number.isFinite(Number(ts));
    const cls = `ann-event-chip${ev.primary ? ' contact' : ''}${marked ? ' marked' : ''}`;
    const labelHtml = ev.shortcut ? `${esc(ev.label)} <kbd>${esc(ev.shortcut)}</kbd>` : esc(ev.label);
    return `<div class="${cls}" data-event-key="${esc(ev.key)}">
      <button type="button" class="ann-event-mark" data-mark-event="${esc(ev.key)}" title="Capture current timestamp for ${esc(ev.label)}">${labelHtml}</button>
      <button type="button" class="ann-event-time mono" data-seek-event="${esc(ev.key)}" ${marked ? '' : 'disabled'} title="Seek video to ${esc(ev.label)}">${esc(formatMs(ts))}</button>
      <button type="button" class="ann-event-clear" data-clear-event="${esc(ev.key)}" aria-label="Clear ${esc(ev.label)}" title="Clear to null">×</button>
    </div>`;
  }).join('');
}

function markAnnotationEvent(eventKey) {
  if (!appState.annotate.activeAction) return;
  const nowMs = Math.round(getCurrentAnnotationTimeMs());
  appState.annotate.events[eventKey] = nowMs;
  renderAnnotationEvents();
  if ($('ann-save-status')) {
    $('ann-save-status').textContent = `Marked ${eventKey.replace(/_/g, ' ')} at ${nowMs} ms`;
  }
}

function clearAnnotationEvent(eventKey) {
  if (!appState.annotate.activeAction) return;
  appState.annotate.events[eventKey] = null;
  renderAnnotationEvents();
}

function populateAnnotationForm(action, audits) {
  const tech = action.labels?.technique || {};
  const contact = action.labels?.contact || {};
  const outcome = action.labels?.outcome || {};
  const delivery = action.delivery || {};

  $('ann-technique-overall').value = tech.overall === 0 || tech.overall === 1 || tech.overall === 2
    ? String(tech.overall)
    : 'unknown';
  $('ann-contact-class').value = contact.contact_class || 'unknown';
  $('ann-shot-type').value = action.labels?.shot_type || 'other';
  $('ann-outcome-class').value = outcome.outcome_class || 'other_unknown';

  const attrs = tech.attributes || {};
  for (const attr of TECHNIQUE_ATTRIBUTES) {
    const sel = $(`ann-attr-${attr}`);
    if (sel) {
      const val = attrs[attr];
      sel.value = val === 0 || val === 1 || val === 2 ? String(val) : 'unknown';
    }
  }

  $('ann-delivery-line').value = delivery.line || 'unknown';
  $('ann-delivery-length').value = delivery.length || 'unknown';
  $('ann-delivery-pace').value = delivery.pace_category || 'unknown';
  $('ann-review-status').value = action.review_status === 'pending' ? 'approved' : (action.review_status || 'approved');
  $('ann-rationale').value = tech.rationale || '';
  const iv = contact.timestamp_interval_ms;
  if ($('ann-contact-earliest')) $('ann-contact-earliest').value = Array.isArray(iv) && iv.length === 2 ? String(iv[0]) : '';
  if ($('ann-contact-latest')) $('ann-contact-latest').value = Array.isArray(iv) && iv.length === 2 ? String(iv[1]) : '';
  const isBlind = Boolean($('ann-blind-mode')?.checked);
  if ($('ann-outcome-class')?.parentElement) $('ann-outcome-class').parentElement.hidden = isBlind;
  if ($('ann-status-badge')) {
    $('ann-status-badge').textContent = isBlind
      ? 'Blinded pilot review (manifest unchanged)'
      : `Current: ${queueStatus(action) === 'draft' ? 'AI draft' : action.review_status || 'pending'}`;
  }

  const auditList = $('ann-audit-history');
  if ($('ann-audit-count')) $('ann-audit-count').textContent = String((audits || []).length);
  if (auditList) {
    auditList.innerHTML = (audits || []).slice().reverse().map((a) => `
      <li>
        <span class="mono">${esc(a.audit_id)}</span> · <strong>${esc(a.reviewer_id)}</strong> · ${esc(a.status)}
        · tech=${esc(techLabel(a.updated_labels?.technique_overall))} · contact=${esc(a.updated_labels?.contact_class || '—')}
        ${a.rationale ? `· “${esc(a.rationale)}”` : ''}
      </li>
    `).join('') || '<li>No versioned review audits recorded for this clip yet.</li>';
  }
}

function readAnnotationFormValues() {
  const technique_attributes = {};
  for (const attr of TECHNIQUE_ATTRIBUTES) {
    technique_attributes[attr] = $(`ann-attr-${attr}`)?.value ?? 'unknown';
  }
  const fallbackReviewer = resolveDefaultReviewerId();
  return {
    reviewer_id: String($('ann-reviewer-id')?.value || '').trim() || fallbackReviewer,
    review_status: $('ann-review-status')?.value || 'approved',
    blind_mode: Boolean($('ann-blind-mode')?.checked),
    contact_earliest_ms: $('ann-contact-earliest')?.value ?? '',
    contact_latest_ms: $('ann-contact-latest')?.value ?? '',
    technique_overall: $('ann-technique-overall')?.value || 'unknown',
    technique_attributes,
    rationale: $('ann-rationale')?.value || '',
    contact_class: $('ann-contact-class')?.value || 'unknown',
    shot_type: $('ann-shot-type')?.value || 'other',
    outcome_class: $('ann-outcome-class')?.value || 'other_unknown',
    delivery_line: $('ann-delivery-line')?.value || 'unknown',
    delivery_length: $('ann-delivery-length')?.value || 'unknown',
    delivery_pace: $('ann-delivery-pace')?.value || 'unknown',
  };
}

async function selectAnnotationAction(actionId) {
  pauseAnnotationVideos();
  setBanner('ann-banner', '');
  try {
    const isBlind = Boolean($('ann-blind-mode')?.checked);
    const baseQ = annotationManifestQuery();
    const blindQ = isBlind ? `${baseQ ? '&' : '?'}blind=true` : '';
    const data = await fetchJson(`/api/annotation/action/${encodeURIComponent(actionId)}${baseQ}${blindQ}`);
    const action = data.action;
    appState.annotate.activeActionId = action.action_id;
    appState.annotate.activeAction = action;
    appState.annotate.activePlayback = data.playback || { front: null, side: null };
    appState.annotate.activeAudits = data.audits || [];
    appState.annotate.offsetMs = Number(action.synchronization?.offset_ms || 0);

    const fps = Number(action.cameras?.side?.fps || action.cameras?.front?.fps || 30);
    appState.annotate.frameStepMs = fps > 0 ? 1000 / fps : 33.33;

    const eventsMap = {};
    for (const ev of ANNOTATION_EVENTS) {
      const existingEv = action.events?.[ev.key];
      eventsMap[ev.key] = existingEv && existingEv.timestamp_ms != null ? Number(existingEv.timestamp_ms) : null;
    }
    appState.annotate.events = eventsMap;

    const hasFront = Boolean(data.playback?.front);
    const hasSide = Boolean(data.playback?.side);
    const stage = $('ann-video-stage');
    const frontCard = $('ann-front-card');
    const sideCard = $('ann-side-card');
    const frontVid = $('ann-video-front');
    const sideVid = $('ann-video-side');

    if (stage) stage.classList.toggle('single', !(hasFront && hasSide));
    if (frontCard) frontCard.hidden = !hasFront;
    if (sideCard) sideCard.hidden = !hasSide;

    if (frontVid) {
      if (hasFront) {
        frontVid.src = apiUrl(data.playback.front);
        frontVid.playbackRate = appState.annotate.playbackRate;
        frontVid.load();
      } else {
        frontVid.removeAttribute('src');
      }
    }
    if (sideVid) {
      if (hasSide) {
        sideVid.src = apiUrl(data.playback.side);
        sideVid.playbackRate = appState.annotate.playbackRate;
        sideVid.load();
      } else {
        sideVid.removeAttribute('src');
      }
    }

    const viewDesc = hasFront && hasSide ? 'Front + Side Synced' : hasFront ? 'Front Single-View' : 'Side Single-View';
    if ($('ann-clip-title')) {
      $('ann-clip-title').textContent = `${action.action_id} · Player ${action.player?.player_id || '—'}`;
    }
    if ($('ann-clip-meta')) {
      $('ann-clip-meta').textContent = `${viewDesc} · ${fps.toFixed(1)} FPS · sync offset ${appState.annotate.offsetMs.toFixed(1)} ms · Space Play/Pause · ←/→ ±${Math.round(appState.annotate.frameStepMs)}ms · C Mark Contact · Ctrl+Enter Save & Next`;
    }

    renderAnnotationQueue();
    renderAnnotationEvents();
    populateAnnotationForm(action, data.audits);
    if ($('ann-save-status')) $('ann-save-status').textContent = '';
    updateAnnotationReadout();
  } catch (err) {
    setBanner('ann-banner', err.message, true);
  }
}

async function loadAnnotationAgreement() {
  const el = $('ann-agreement-summary');
  if (!el) return;
  try {
    const report = await fetchJson('/api/annotation/pilot-report');
    if (report.overlap_actions > 0) {
      el.textContent = `Overlap: ${report.overlap_actions} · Tech κw ${fmt(report.technique?.kappa, 2)} · Contact κ ${fmt(report.contact?.kappa, 2)} · Pilot: ${report.pilot_passed ? 'PASS' : 'REVIEW'}`;
    } else {
      el.textContent = `Audits: ${report.total_audits} · Overlap: 0`;
    }
    if ($('ann-disagreement-count')) $('ann-disagreement-count').textContent = String(report.disagreement_count || 0);
    if ($('ann-pilot-gates') && report.gates) {
      $('ann-pilot-gates').innerHTML = Object.entries(report.gates).map(([k, g]) => `
        <span class="kv-pill">${esc(k.replaceAll('_', ' '))}: <strong>${g.value != null ? fmt(g.value, 2) : '—'}</strong> (${g.passed ? 'PASS' : 'PENDING'})</span>
      `).join('');
    }
    if ($('ann-disagreement-rows')) {
      const rows = report.disagreement_table || [];
      $('ann-disagreement-rows').innerHTML = rows.map((r) => `
        <tr>
          <td class="mono">${esc(r.action_id)}</td>
          <td>${esc(r.reviewer_a)} vs ${esc(r.reviewer_b)}</td>
          <td>${esc(techLabel(r.technique_a))} vs ${esc(techLabel(r.technique_b))}${r.severe_technique_disagreement ? ' ⚠' : ''}</td>
          <td>${esc(r.contact_a)} vs ${esc(r.contact_b)}</td>
          <td>${esc(formatShotLabel(r.shot_type_a))} vs ${esc(formatShotLabel(r.shot_type_b))}</td>
          <td class="mono num">${r.contact_delta_ms != null ? `${fmt(r.contact_delta_ms, 0)} ms` : '—'}</td>
          <td>${esc((r.disagreement_fields || []).join(', '))}</td>
        </tr>
      `).join('') || '<tr><td colspan="7">No inter-reviewer disagreements recorded.</td></tr>';
    }
  } catch (_) {
    el.textContent = 'Agreement: —';
  }
}

async function loadAnnotationQueue(preferredActionId = null) {
  setBanner('ann-banner', '');
  try {
    const data = await fetchJson(`/api/annotation/queue${annotationManifestQuery()}`);
    appState.annotate.loaded = true;
    appState.annotate.manifestDisplay = data.manifest_path || '';
    if ($('ann-manifest-input') && data.manifest_path) {
      $('ann-manifest-input').placeholder = data.manifest_path;
    }
    appState.annotate.counts = data.counts || { total: 0, approved: 0, pending: 0, unreviewed: 0 };
    appState.annotate.items = data.items || [];
    renderAnnotationQueue();

    const filtered = filterAnnotationQueue(
      appState.annotate.items,
      appState.annotate.filter,
      appState.annotate.search,
    );
    const nextId = (preferredActionId && appState.annotate.items.some((i) => i.action_id === preferredActionId))
      ? preferredActionId
      : (filtered[0]?.action_id || appState.annotate.items[0]?.action_id || null);
    if (nextId) {
      await selectAnnotationAction(nextId);
    } else {
      appState.annotate.activeActionId = null;
      appState.annotate.activeAction = null;
      renderAnnotationEvents();
    }
  } catch (err) {
    setBanner('ann-banner', err.message, true);
  }
}

function getNextAnnotationActionId() {
  const filtered = filterAnnotationQueue(
    appState.annotate.items,
    appState.annotate.filter,
    appState.annotate.search,
  );
  if (!filtered.length) return null;
  const idx = filtered.findIndex((i) => i.action_id === appState.annotate.activeActionId);
  if (idx < 0) return filtered[0].action_id;
  return filtered[(idx + 1) % filtered.length].action_id;
}

async function saveCurrentAnnotation(advanceNext = true) {
  const actionId = appState.annotate.activeActionId;
  if (!actionId) return;
  const statusEl = $('ann-save-status');
  if (statusEl) statusEl.textContent = 'Saving…';

  const currentFiltered = filterAnnotationQueue(
    appState.annotate.items,
    appState.annotate.filter,
    appState.annotate.search,
  );
  const curIdx = currentFiltered.findIndex((i) => i.action_id === actionId);
  const fallbackNext = curIdx >= 0 && currentFiltered.length > 1
    ? currentFiltered[(curIdx + 1) % currentFiltered.length].action_id
    : actionId;

  try {
    const payload = buildAnnotationPayload(readAnnotationFormValues(), appState.annotate.events);
    const saved = await fetchJson(`/api/annotation/action/${encodeURIComponent(actionId)}${annotationManifestQuery()}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (statusEl) {
      statusEl.textContent = `Saved ${saved.audit?.audit_id || ''} (${saved.action?.review_status})`;
    }
    await loadAnnotationAgreement();
    const nextTarget = advanceNext ? fallbackNext : actionId;
    await loadAnnotationQueue(nextTarget);
  } catch (err) {
    if (statusEl) statusEl.textContent = err.message;
    setBanner('ann-banner', err.message, true);
  }
}

function bindAnnotationEvents() {
  $('ann-manifest-form')?.addEventListener('submit', (e) => {
    e.preventDefault();
    appState.annotate.manifestParam = $('ann-manifest-input')?.value.trim() || '';
    loadAnnotationQueue();
    loadAnnotationAgreement();
  });

  $('ann-filter-tabs')?.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-ann-filter]');
    if (!btn) return;
    appState.annotate.filter = btn.dataset.annFilter;
    document.querySelectorAll('#ann-filter-tabs [data-ann-filter]').forEach((b) => {
      b.classList.toggle('active', b === btn);
    });
    renderAnnotationQueue();
  });

  $('ann-search')?.addEventListener('input', (e) => {
    appState.annotate.search = e.target.value;
    renderAnnotationQueue();
  });

  $('ann-blind-mode')?.addEventListener('change', () => {
    if (appState.annotate.activeActionId) {
      selectAnnotationAction(appState.annotate.activeActionId);
    }
  });

  $('ann-queue-list')?.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-ann-action-id]');
    if (btn) selectAnnotationAction(btn.dataset.annActionId);
  });

  $('ann-play-btn')?.addEventListener('click', toggleAnnotationPlay);
  $('ann-step-back')?.addEventListener('click', () => stepAnnotationFrame(-1));
  $('ann-step-fwd')?.addEventListener('click', () => stepAnnotationFrame(1));

  $('ann-scrubber')?.addEventListener('input', (e) => {
    pauseAnnotationVideos();
    seekAnnotationMs(Number(e.target.value));
  });

  $('ann-speed-controls')?.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-speed]');
    if (btn) setAnnotationSpeed(Number(btn.dataset.speed));
  });

  const frontVid = $('ann-video-front');
  const sideVid = $('ann-video-side');
  for (const vid of [frontVid, sideVid]) {
    if (!vid) continue;
    vid.addEventListener('loadedmetadata', updateAnnotationReadout);
    vid.addEventListener('timeupdate', () => {
      if (appState.annotate.syncing) return;
      const { primary, secondary, hasFront, hasSide } = getAnnotationVideos();
      if (vid === primary) {
        if (hasFront && hasSide && secondary && !primary.paused) {
          const expectedSec = Math.max(0, (primary.currentTime * 1000 - appState.annotate.offsetMs) / 1000);
          if (Math.abs(secondary.currentTime - expectedSec) > 0.08) {
            appState.annotate.syncing = true;
            secondary.currentTime = Number.isFinite(secondary.duration) && secondary.duration > 0
              ? Math.min(secondary.duration, expectedSec)
              : expectedSec;
            appState.annotate.syncing = false;
          }
        }
        updateAnnotationReadout();
      }
    });
    vid.addEventListener('ended', () => {
      const { primary } = getAnnotationVideos();
      if (vid === primary) pauseAnnotationVideos();
    });
  }

  $('ann-mark-contact')?.addEventListener('click', () => markAnnotationEvent('bat_ball_contact'));

  $('ann-events-grid')?.addEventListener('click', (e) => {
    const markBtn = e.target.closest('[data-mark-event]');
    if (markBtn) {
      markAnnotationEvent(markBtn.dataset.markEvent);
      return;
    }
    const seekBtn = e.target.closest('[data-seek-event]');
    if (seekBtn) {
      const ts = appState.annotate.events[seekBtn.dataset.seekEvent];
      if (ts != null) {
        pauseAnnotationVideos();
        seekAnnotationMs(Number(ts));
      }
      return;
    }
    const clearBtn = e.target.closest('[data-clear-event]');
    if (clearBtn) {
      clearAnnotationEvent(clearBtn.dataset.clearEvent);
    }
  });

  $('ann-reviewer-id')?.addEventListener('change', (e) => {
    const val = String(e.target?.value || '').trim();
    if (val) {
      try { window.localStorage?.setItem('pitchlab.reviewer_id', val); } catch (_) {}
    } else {
      applyAutoReviewerId();
    }
  });

  $('ann-form')?.addEventListener('submit', (e) => {
    e.preventDefault();
    saveCurrentAnnotation(true);
  });

  $('ann-save')?.addEventListener('click', () => saveCurrentAnnotation(false));

  $('ann-skip')?.addEventListener('click', () => {
    const nextId = getNextAnnotationActionId();
    if (nextId) selectAnnotationAction(nextId);
  });

  document.addEventListener('keydown', (e) => {
    const section = $('annotate');
    if (!section || section.hidden) return;
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault();
      saveCurrentAnnotation(true);
      return;
    }
    const tag = (e.target?.tagName || '').toLowerCase();
    if (tag === 'input' || tag === 'textarea' || tag === 'select' || e.target?.isContentEditable) {
      return;
    }
    if (e.code === 'Space') {
      e.preventDefault();
      toggleAnnotationPlay();
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault();
      stepAnnotationFrame(-1);
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      stepAnnotationFrame(1);
    } else if (e.key === 'c' || e.key === 'C') {
      e.preventDefault();
      markAnnotationEvent('bat_ball_contact');
    }
  });
}

function handleHash() {
  let page = 'analyze';
  if (location.hash.startsWith('#evaluation')) page = 'evaluation';
  else if (location.hash.startsWith('#annotate')) page = 'annotate';
  switchPage(page);
}

async function init() {
  await loadRuntime();
  handleHash();
  await loadSavedJobs();
  try {
    const ev = await fetchJson('/api/evaluation');
    appState.evaluation = ev;
    if (ev.actions?.some(r => r.telemetry_url)) $('open-example').disabled = false;
    const displayModel = String(ev.model_version || 'pitchlab').replace(/^cricketlab-/i, 'pitchlab-');
    $('model-tag').textContent = `${displayModel} · ${ev.backend} · DINOv3 ${ev.enable_dino ? 'ON' : 'OFF'}`;
    $('eval-summary-line').textContent = `${ev.summary.actions} held-out batting actions across ${ev.summary.players} independent players · Horizons: ${(ev.horizons_ms || []).join(' / ')} ms pre-contact.`;
    const hasDrafts = (ev.actions || []).some((a) => String(a.truth?.rationale || '').includes('auto_sam3d_v1'));
    const singleViewOnly = (ev.actions || []).length > 0 && (ev.actions || []).every((a) => !(a.has_front && a.has_side));
    const notes = [`Backend: ${ev.backend === 'real' ? 'Real GPU (SAM 3D Body + YOLO)' : 'Deterministic Mock Fixture'}`];
    if (!ev.extractor_version || ev.extractor_version < 3) notes.push('Archived results predate the current batter tracking and cutoff checks');
    if (singleViewOnly) notes.push('Single-camera evaluation (front view explicitly masked)');
    if (hasDrafts) notes.push('Labels include AI-assisted auto_sam3d_v1 drafts pending coach review in Annotation');
    setBanner('eval-banner', notes.join(' · '), false);
    renderHorizonTabs();
    renderKpis();
    renderConfusionAndAbstentions();
    drawHorizonChart();
    renderAblations();
    renderActionTable();
    loadMovementAnalysis();
    if (ev.actions?.length) {
      selectHeldOutAction(ev.actions[0].action_id);
    }
  } catch (err) {
    setBanner('eval-banner', err.message, true);
  }
}

if (typeof window !== 'undefined' && typeof document !== 'undefined') {
  bindEvents();
  init();
}

if (typeof module !== 'undefined') {
  module.exports = {
    forecastWindow,
    VERDICTS,
    ANNOTATION_EVENTS,
    TECHNIQUE_ATTRIBUTES,
    verdictBadge,
    techLabel,
    formatAttributeLabel,
    formatShotLabel,
    fmt,
    pct,
    formatMs,
    parseTechScore,
    isGraded, shotResult, shotLabel, executionGradeLabel, forecastName,
    filterAnnotationQueue,
    buildAnnotationPayload,
  };
}
