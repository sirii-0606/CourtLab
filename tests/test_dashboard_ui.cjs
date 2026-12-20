const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const app = require('../web/app.js');

test('PitchLab UI formatting and verdict badges', () => {
  assert.equal(app.techLabel(2), 'Good');
  assert.equal(app.techLabel(1), 'Acceptable');
  assert.equal(app.techLabel(0), 'Poor');
  assert.equal(app.formatAttributeLabel('head_stability'), 'Head stability');
  assert.equal(app.formatAttributeLabel('footwork_stride'), 'Footwork & stride');
  assert.equal(app.formatAttributeLabel('backlift_bat_path'), 'Backlift & bat path');
  assert.equal(app.formatShotLabel('cover_drive'), 'Cover drive');
  assert.equal(app.formatShotLabel(''), '—');
  assert.equal(app.pct(0.845), '84.5%');
  assert.equal(app.fmt(0.12345, 3), '0.123');
  const badge = app.verdictBadge('GOOD_TECHNIQUE');
  assert.match(badge, /Good technique/i);
  assert.match(badge, /badge good/);
});

test('PitchLab HTML includes multi-horizon, ablation, dual-camera upload, and studio containers', () => {
  const html = fs.readFileSync(path.resolve(__dirname, '../web/index.html'), 'utf8');
  for (const id of ['horizon-tabs', 'horizon-chart', 'umap-canvas', 'ablation-rows', 'eval-studio', 'front-file', 'side-file', 'upload-studio']) {
    assert.ok(html.includes(`id="${id}"`), `Missing element #${id} in web/index.html`);
  }
});

test('PitchLab HTML includes Annotation nav tab and Manual Annotation Studio elements', () => {
  const html = fs.readFileSync(path.resolve(__dirname, '../web/index.html'), 'utf8');
  assert.ok(html.includes('data-page="annotate"'), 'Missing sidebar nav tab data-page="annotate"');
  const requiredIds = [
    'annotate',
    'ann-manifest-form',
    'ann-manifest-input',
    'ann-agreement-summary',
    'ann-progress-bar',
    'ann-progress-text',
    'ann-filter-tabs',
    'ann-search',
    'ann-queue-list',
    'ann-video-stage',
    'ann-video-front',
    'ann-video-side',
    'ann-play-btn',
    'ann-step-back',
    'ann-step-fwd',
    'ann-scrubber',
    'ann-speed-controls',
    'ann-time-readout',
    'ann-mark-contact',
    'ann-events-grid',
    'ann-form',
    'ann-technique-overall',
    'ann-attr-head_stability',
    'ann-attr-footwork_stride',
    'ann-attr-balance_alignment',
    'ann-attr-backlift_bat_path',
    'ann-attr-body_rotation',
    'ann-rationale',
    'ann-contact-class',
    'ann-shot-type',
    'ann-delivery-line',
    'ann-delivery-length',
    'ann-delivery-pace',
    'ann-outcome-class',
    'ann-reviewer-id',
    'ann-save-next',
    'ann-skip',
  ];
  for (const id of requiredIds) {
    assert.ok(html.includes(`id="${id}"`), `Missing annotation studio element #${id} in web/index.html`);
  }
});

test('Manual Annotation Studio helpers preserve unknown labels and nullable events', () => {
  assert.equal(app.formatMs(null), 'unset');
  assert.equal(app.formatMs(undefined), 'unset');
  assert.equal(app.formatMs(582.4), '582 ms');
  assert.equal(app.parseTechScore('2'), 2);
  assert.equal(app.parseTechScore('0'), 0);
  assert.equal(app.parseTechScore('unknown'), 'unknown');
  assert.equal(app.parseTechScore(''), 'unknown');

  const queue = [
    { action_id: 'ACT_1', player_id: 'P01', review_status: 'pending', labels: { shot_type: 'cover_drive' } },
    { action_id: 'ACT_2', player_id: 'P02', review_status: 'approved', labels: { shot_type: 'pull' } },
    { action_id: 'ACT_3', player_id: 'P03', review_status: 'adjudicated', labels: { shot_type: 'cut' } },
  ];
  assert.equal(app.filterAnnotationQueue(queue, 'all', '').length, 3);
  assert.deepEqual(app.filterAnnotationQueue(queue, 'pending', '').map((x) => x.action_id), ['ACT_1']);
  assert.deepEqual(app.filterAnnotationQueue(queue, 'approved', '').map((x) => x.action_id), ['ACT_2', 'ACT_3']);
  assert.deepEqual(app.filterAnnotationQueue(queue, 'all', 'pull').map((x) => x.action_id), ['ACT_2']);

  const payload = app.buildAnnotationPayload(
    {
      reviewer_id: 'coach_02',
      review_status: 'approved',
      technique_overall: 'unknown',
      technique_attributes: {
        head_stability: '2',
        footwork_stride: '1',
        balance_alignment: '0',
        backlift_bat_path: 'unknown',
        body_rotation: '',
      },
      rationale: 'Clean alignment',
      contact_class: 'clean',
      shot_type: 'cover_drive',
      outcome_class: 'four',
      delivery_line: 'off_stump',
      delivery_length: 'full',
      delivery_pace: 'fast',
    },
    { stance: 100, bat_ball_contact: 615.4, trigger: null },
  );

  assert.equal(payload.technique_overall, 'unknown');
  assert.equal(payload.technique_attributes.head_stability, 2);
  assert.equal(payload.technique_attributes.balance_alignment, 0);
  assert.equal(payload.technique_attributes.backlift_bat_path, 'unknown');
  assert.equal(payload.technique_attributes.body_rotation, 'unknown');
  assert.equal(payload.events.stance, 100);
  assert.equal(payload.events.bat_ball_contact, 615.4);
  assert.equal(payload.events.trigger, null);
  assert.equal(payload.events.action_end, null);
  assert.equal(payload.delivery.line, 'off_stump');
});

test('Withhold scores when a prediction abstains or is unavailable', () => {
  assert.equal(app.isGraded({shot_verdict:'GOOD_TECHNIQUE',status:'prediction_available'}), true);
  assert.equal(app.isGraded({shot_verdict:'POOR_TECHNIQUE',status:'out_of_distribution'}), false);
  assert.equal(app.isGraded({shot_verdict:'INSUFFICIENT_EVIDENCE'}), false);
  assert.equal(app.isGraded(null), false);
});
test('Batting result handles legacy scores and respects abstention', () => {
  const pred = {shot_verdict:'ACCEPTABLE_TECHNIQUE',good_vs_bad_score:0.5};
  assert.equal(app.shotLabel(pred), 'Good shot');
  assert.equal(app.shotLabel({...pred,good_vs_bad_score:0.49}), 'Bad shot');
  assert.equal(app.shotLabel({...pred,status:'out_of_distribution'}), 'Unable to grade');
  assert.equal(app.shotLabel({shot_verdict:'INSUFFICIENT_EVIDENCE'}), 'Unable to grade');
});

test('Coach approval counts exclude the automated draft reviewer', () => {
  const entries = ['coach_01', 'auto_sam3d_v1'].map(coach_id => ({review_status:'approved',coach_id}));
  assert.deepEqual(app.filterAnnotationQueue(entries,'approved'), [entries[0]]);
  assert.deepEqual(app.filterAnnotationQueue(entries,'draft'), [entries[1]]);
});

test('PitchLab dashboard branding and overlay contracts remain consistent', () => {
  const html = fs.readFileSync(path.resolve(__dirname, '../web/index.html'), 'utf8');
  const css = fs.readFileSync(path.resolve(__dirname, '../web/styles.css'), 'utf8');
  const js = fs.readFileSync(path.resolve(__dirname, '../web/app.js'), 'utf8');

  assert.match(html, /<title>PitchLab\b/);
  assert.ok(html.includes('rel="icon"'), 'Missing inline PitchLab favicon in web/index.html');
  for (const page of ['analyze', 'evaluation', 'annotate']) {
    assert.ok(html.includes(`data-page="${page}"`), `Missing nav tab for ${page}`);
  }
  for (const stale of [/cricketlab/i, /court\s*lab/i, /tennis/i]) {
    assert.doesNotMatch(html, stale, `Stale branding ${stale} found in web/index.html`);
    assert.doesNotMatch(css, stale, `Stale branding ${stale} found in web/styles.css`);
  }
  assert.doesNotMatch(js, /court\s*lab|tennis/i, 'Stale branding found in web/app.js');
  for (const ctl of ['showCrop', 'showPose', 'showBat', 'showBall', 'showDino']) {
    assert.ok(js.includes(`data-ctl="${ctl}"`), `Missing overlay toggle ${ctl} in web/app.js`);
  }
  assert.ok(js.includes("'pitchlab'") && js.includes("'-forecast.json'"), 'Export filename should default to PitchLab');
});

test('Low support or near ties leave the forecast open', () => {
  assert.equal(app.forecastName({cover_drive:.2882,straight_drive:.0761,cut:.2929,pull:.0921,defensive:.0859,flick:.0592,other:.1056}),null);
  assert.equal(app.forecastName({cut:.293,cover_drive:.28,pull:.23,other:.197}),null);
  assert.equal(app.forecastName({cut:.51,cover_drive:.49}),null);
  assert.equal(app.forecastName({cut:.23,cover_drive:.77}),'Cover drive');
});

test('Research prototype UI preserves acceptable grade, blinded review, intervals, and benchmark containers', () => {
  assert.equal(app.executionGradeLabel({ shot_verdict: 'ACCEPTABLE_TECHNIQUE', status: 'prediction_available' }), 'Acceptable execution');
  assert.equal(app.executionGradeLabel({ shot_verdict: 'GOOD_TECHNIQUE', status: 'prediction_available' }), 'Good execution');
  assert.equal(app.executionGradeLabel({ shot_verdict: 'POOR_TECHNIQUE', status: 'prediction_available' }), 'Poor execution');
  assert.equal(app.executionGradeLabel({ shot_verdict: 'OUT_OF_DISTRIBUTION', status: 'out_of_distribution' }), 'Unable to grade');

  const payload = app.buildAnnotationPayload(
    {
      reviewer_id: 'rev_pilot_1',
      blind_mode: true,
      contact_earliest_ms: '980',
      contact_latest_ms: '1020',
      technique_overall: '1',
      contact_class: 'clean',
      shot_type: 'defensive',
    },
    { bat_ball_contact: 1000 },
  );
  assert.equal(payload.blind_mode, true);
  assert.deepEqual(payload.contact_interval_ms, [980, 1020]);

  const html = fs.readFileSync(path.resolve(__dirname, '../web/index.html'), 'utf8');
  for (const id of [
    'confusion-table',
    'abstentions-list',
    'good-vs-poor-disclosure',
    'movement-panel',
    'movement-rows',
    'ann-blind-mode',
    'ann-contact-earliest',
    'ann-contact-latest',
    'ann-pilot-gates',
    'ann-disagreement-rows',
  ]) {
    assert.ok(html.includes(`id="${id}"`), `Missing research-plan UI element #${id} in web/index.html`);
  }
});

test('selected horizon hides later frames and rolling grades', () => {
  const telemetry = {
    frames: [100, 200, 300].map(timestamp_ms => ({timestamp_ms})),
    prediction_timeline: [1, 2, 3], pre_contact_last_step: 2
  };
  const early = app.forecastWindow(telemetry, {prediction_time_ms: 200}, 300);
  assert.equal(early.frames.length, 2);
  assert.deepEqual(early.timeline, [1, 2]);
  assert.equal(early.preLast, 1);
  assert.equal(app.forecastWindow(telemetry, {}, 500).frames.length, 0);
  assert.equal(app.forecastWindow(telemetry, {}, null).frames.length, 3);
});
