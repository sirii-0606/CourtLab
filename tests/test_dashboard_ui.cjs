const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

test('missing video response keeps the rerun button disabled', async () => {
  const elements = new Map();
  const handlers = new Map();
  const document = {
    hidden: true,
    querySelectorAll: () => [],
    getElementById(id) {
      if (!elements.has(id)) {
        elements.set(id, {
          value: '',
          classList: { toggle() {} },
          addEventListener: (event, handler) => handlers.set(`${id}:${event}`, handler),
        });
      }
      return elements.get(id);
    },
  };
  const pending = new Promise(() => {});
  const context = vm.createContext({
    document,
    window: { addEventListener() {} },
    ResizeObserver: class { observe() {} },
    setTimeout() {},
    fetch: (url) => url === '/api/batch'
      ? Promise.resolve({ ok: false, json: async () => ({ missing_videos: 3, error: 'Restore test videos' }) })
      : pending,
  });
  vm.runInContext(fs.readFileSync(path.join(__dirname, '../web/app.js'), 'utf8'), context);
  await handlers.get('batch:click')();
  assert.equal(elements.get('batch').disabled, true);
  assert.match(elements.get('rerun-help').textContent, /3 missing videos/);
  assert.match(vm.runInContext("badge({ status: 'unexpected' })", context), /No placement/);
  assert.match(vm.runInContext("buildCourtSvgNotice('No court homography')", context), /UNAVAILABLE IN CURRENT PIPELINE/);
  const lockedCourtHtml = vm.runInContext(
    "buildCourtModule({ court: { detected: true, hitter_side: 'near', contact_pos_m: [4.2, 22.1], distance_covered_m: 3.45, locked_frames: 6, total_frames: 8 } }, 'fallback')",
    context,
  );
  assert.match(lockedCourtHtml, /<canvas class="court-canvas"/);
  assert.match(lockedCourtHtml, /Locks: 6\/8/);
  assert.match(lockedCourtHtml, /Ball tracking: Unavailable/);
  assert.match(
    vm.runInContext("buildCourtModule({ court: { detected: false, reason: 'Non-broadcast angle' } }, 'fallback')", context),
    /UNAVAILABLE IN CURRENT PIPELINE/,
  );
  assert.match(vm.runInContext("buildNarrativeCards({ status: 'ok', region: 'GOOD_SHOT', class_probabilities: { good: 0.8, not_good: 0.2 }, centroid_cosine_similarities: { good: 0.7, not_good: -0.6 }, ood_distance: 0.1, ood_threshold: 0.3, ood_k: 3, neighbors: [] }, null)", context), /Unavailable \(archive\)/);
  assert.match(vm.runInContext(`buildNarrativeCards(
    { status: 'ok', region: 'NOT_GOOD_SHOT', class_probabilities: { good: 0.2, not_good: 0.8 }, not_good_probability_threshold: 0.5, centroid_cosine_similarities: { good: -0.4, not_good: 0.6 }, ood_distance: 0.12, ood_threshold: 0.35, ood_k: 3, neighbors: [{ clip_id: 'ref01', label: 'not_good', cosine: 0.88 }] },
    { phases: { sample_positions: { contact: 0 }, frame_numbers: { preparation: 0, load: 3, contact: 6, follow_through: 9 }, method: 'sustained_torso_normalized_wrist_motion', swing_score: 3.4, arm_excursion: 1.1, hitter_image_motion: 2.3 },
      dinov3_similarity: { matrix: [[1.0, 0.91], [0.91, 1.0]] },
      frames: [{ frame_number: 6, interpolated_box: false, hitter_bbox_xyxy: [10, 10, 40, 60], hitter_mesh_coverage_ratio: 0.02, other_person_bboxes: [{ track_id: 1 }],
                 pose_mhr70: { wrist_speed_l: 1.2, wrist_speed_r: 4.5, torso_twist_cos: 0.72 },
                 dino: { layer: 6, grid_hw: [14, 14], pooled_2x2_norms: [[1.1, 2.4], [0.9, 1.3]], patch_l2_norms: [[1.0, 2.0]] } }] }
  )`, context), /Right wrist \(4\.50 torso\/s\)/);
});

test('vercel runtime and proxy handlers support archive fallback and cloud redirects', async () => {
  const runtimeHandler = require('../api/runtime.js');
  const proxyHandler = require('../api/proxy.js');

  const callHandler = (handler, { method = 'GET', url = '/', query = {}, headers = {} } = {}) =>
    new Promise((resolve) => {
      const resHeaders = {};
      const chunks = [];
      const req = { method, url, query, headers, async *[Symbol.asyncIterator]() {} };
      const res = {
        statusCode: 200,
        setHeader: (k, v) => { resHeaders[k.toLowerCase()] = String(v); },
        end: (data) => {
          if (data) chunks.push(Buffer.isBuffer(data) ? data : Buffer.from(data));
          resolve({ status: res.statusCode, headers: resHeaders, body: Buffer.concat(chunks) });
        },
        write: (data) => { chunks.push(Buffer.isBuffer(data) ? data : Buffer.from(data)); },
        on: () => {},
        once: () => {},
        emit: () => {},
      };
      Promise.resolve(handler(req, res)).catch((err) => resolve({ status: 500, headers: {}, body: Buffer.from(err.message) }));
    });

  const prevBackend = process.env.COURT_LAB_BACKEND_URL;
  try {
    delete process.env.COURT_LAB_BACKEND_URL;
    const rtArchive = await callHandler(runtimeHandler, { url: '/api/runtime' });
    assert.equal(rtArchive.status, 200);
    assert.deepEqual(JSON.parse(rtArchive.body.toString('utf8')), {
      mode: 'archive',
      backendUrl: null,
      maxUploadBytes: 200 * 1024 * 1024,
    });

    const evalRes = await callHandler(proxyHandler, { url: '/api/proxy?path=/api/evaluation', query: { path: '/api/evaluation' } });
    assert.equal(evalRes.status, 200);
    const evalData = JSON.parse(evalRes.body.toString('utf8'));
    assert.equal(evalData.clips.length, 132);
    assert.equal(evalData.test_manifest, '/downloads/test.jsonl');

    const postBlocked = await callHandler(proxyHandler, { method: 'POST', url: '/api/proxy?path=/api/place', query: { path: '/api/place' } });
    assert.equal(postBlocked.status, 503);

    process.env.COURT_LAB_BACKEND_URL = 'https://example--court-lab-web.modal.run/';
    const rtCloud = await callHandler(runtimeHandler, { url: '/api/runtime' });
    assert.equal(JSON.parse(rtCloud.body.toString('utf8')).mode, 'cloud');
    assert.equal(JSON.parse(rtCloud.body.toString('utf8')).backendUrl, 'https://example--court-lab-web.modal.run');

    const redirectRes = await callHandler(proxyHandler, {
      url: '/api/proxy?path=/media/0/playback',
      query: { path: '/media/0/playback' },
    });
    assert.equal(redirectRes.status, 307);
    assert.equal(redirectRes.headers.location, 'https://example--court-lab-web.modal.run/media/0/playback');
  } finally {
    if (prevBackend === undefined) delete process.env.COURT_LAB_BACKEND_URL;
    else process.env.COURT_LAB_BACKEND_URL = prevBackend;
  }
});
