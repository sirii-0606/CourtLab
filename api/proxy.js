const fs = require('node:fs');
const path = require('node:path');

const ROOT = path.resolve(__dirname, '..');
const ARCHIVE_DIR = path.join(ROOT, 'artifacts', 'cricket-pilot');

const MIME_TYPES = {
  '.json': 'application/json; charset=utf-8',
  '.jsonl': 'application/x-ndjson; charset=utf-8',
  '.jpg': 'image/jpeg',
  '.png': 'image/png',
  '.mp4': 'video/mp4',
  '.log': 'text/plain; charset=utf-8',
};

function normalizeBackendUrl(raw) {
  const value = String(raw || '').trim().replace(/\/+$/, '');
  if (!value) return null;
  try {
    const parsed = new URL(value);
    if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') return null;
    return parsed.origin + parsed.pathname.replace(/\/+$/, '');
  } catch {
    return null;
  }
}

function sendJson(res, status, data) {
  const payload = JSON.stringify(data);
  res.statusCode = status;
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.setHeader('Cache-Control', 'no-store');
  res.setHeader('Content-Length', Buffer.byteLength(payload));
  res.end(payload);
}

function sendFile(res, filePath, overrideType) {
  if (!fs.existsSync(filePath) || !fs.statSync(filePath).isFile()) {
    return sendJson(res, 404, { error: 'File not found.' });
  }
  const stat = fs.statSync(filePath);
  const ext = path.extname(filePath).toLowerCase();
  res.statusCode = 200;
  res.setHeader('Content-Type', overrideType || MIME_TYPES[ext] || 'application/octet-stream');
  res.setHeader('Content-Length', stat.size);
  fs.createReadStream(filePath).pipe(res);
}

function serveArchiveFallback(req, res, targetPath) {
  if (req.method !== 'GET') {
    return sendJson(res, 503, {
      error: 'Live video analysis requires PITCHLAB_BACKEND_URL (or CRICKETLAB_BACKEND_URL) pointing to your Modal or FastAPI server.',
    });
  }
  if (targetPath === '/api/evaluation') {
    const evalPath = path.join(ARCHIVE_DIR, 'evaluation.json');
    if (!fs.existsSync(evalPath)) return sendJson(res, 404, { error: 'Archived evaluation not found.' });
    const report = JSON.parse(fs.readFileSync(evalPath, 'utf8'));
    const ablPath = path.join(ARCHIVE_DIR, 'ablations.json');
    if (fs.existsSync(ablPath)) report.ablations = JSON.parse(fs.readFileSync(ablPath, 'utf8'));
    return sendJson(res, 200, report);
  }
  if (targetPath === '/api/ablations') {
    return sendFile(res, path.join(ARCHIVE_DIR, 'ablations.json'), 'application/json; charset=utf-8');
  }
  if (targetPath === '/api/uploads') {
    return sendJson(res, 200, []);
  }
  if (targetPath === '/downloads/evaluation.json') {
    return sendFile(res, path.join(ARCHIVE_DIR, 'evaluation.json'), 'application/json; charset=utf-8');
  }
  if (targetPath === '/downloads/ablations.json') {
    return sendFile(res, path.join(ARCHIVE_DIR, 'ablations.json'), 'application/json; charset=utf-8');
  }
  if (targetPath === '/downloads/test.jsonl') {
    return sendFile(res, path.join(ARCHIVE_DIR, 'dataset', 'manifests', 'test.jsonl'), 'application/x-ndjson; charset=utf-8');
  }

  const telMatch = /^\/media\/actions\/([A-Za-z0-9._-]+)\/telemetry$/.exec(targetPath);
  if (telMatch) {
    return sendFile(res, path.join(ARCHIVE_DIR, 'telemetry', `${telMatch[1]}.json`), 'application/json; charset=utf-8');
  }
  const frameMatch = /^\/media\/actions\/([A-Za-z0-9._-]+)\/frames\/(front|side)\/([0-9]{3}\.jpg)$/.exec(targetPath);
  if (frameMatch) {
    return sendFile(res, path.join(ARCHIVE_DIR, 'frames', frameMatch[1], frameMatch[2], frameMatch[3]), 'image/jpeg');
  }
  return sendJson(res, 404, { error: 'File not found.' });
}

async function readBody(req) {
  const chunks = [];
  for await (const chunk of req) chunks.push(chunk);
  return Buffer.concat(chunks);
}

module.exports = async function handler(req, res) {
  const parsed = new URL(req.url, 'http://localhost');
  const rawPath = req.query?.path || parsed.searchParams.get('path') || parsed.pathname;
  const targetPath = String(rawPath).startsWith('/') ? String(rawPath) : `/${rawPath}`;
  if (!/^\/(api|media|downloads)(\/|$)/.test(targetPath) || targetPath.includes('..')) {
    return sendJson(res, 404, { error: 'Not found.' });
  }

  const backendUrl = normalizeBackendUrl(process.env.PITCHLAB_BACKEND_URL || process.env.CRICKETLAB_BACKEND_URL);
  if (!backendUrl) {
    return serveArchiveFallback(req, res, targetPath);
  }

  try {
    const forwardHeaders = {};
    for (const key of ['content-type', 'range']) {
      if (req.headers[key]) forwardHeaders[key] = req.headers[key];
    }
    const init = { method: req.method, headers: forwardHeaders };
    if (req.method !== 'GET' && req.method !== 'HEAD') {
      init.body = await readBody(req);
    }
    const upstream = await fetch(`${backendUrl}${targetPath}`, init);
    res.statusCode = upstream.status;
    for (const h of ['content-type', 'cache-control', 'accept-ranges', 'content-range']) {
      const val = upstream.headers.get(h);
      if (val) res.setHeader(h, val);
    }
    const buf = Buffer.from(await upstream.arrayBuffer());
    res.setHeader('Content-Length', buf.length);
    res.end(buf);
  } catch (error) {
    if (req.method === 'GET') {
      return serveArchiveFallback(req, res, targetPath);
    }
    return sendJson(res, 502, { error: `PitchLab backend unreachable: ${error.message}` });
  }
};
