const fs = require('node:fs');
const path = require('node:path');

const ROOT = path.resolve(__dirname, '..');
const ARCHIVE_DIR = path.join(ROOT, 'artifacts', 'v4.2');
const TESTING_DIR = path.join(ROOT, 'data', 'testing');
const MANIFEST_PATH = path.join(TESTING_DIR, 'test.jsonl');

const MIME_TYPES = {
  '.json': 'application/json; charset=utf-8',
  '.jsonl': 'application/x-ndjson; charset=utf-8',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.png': 'image/png',
  '.mp4': 'video/mp4',
  '.txt': 'text/plain; charset=utf-8',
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

function sendFile(res, req, filePath, overrideType) {
  if (!fs.existsSync(filePath) || !fs.statSync(filePath).isFile()) {
    return sendJson(res, 404, { error: 'File not found.' });
  }
  const stat = fs.statSync(filePath);
  const ext = path.extname(filePath).toLowerCase();
  const contentType = overrideType || MIME_TYPES[ext] || 'application/octet-stream';
  const rangeHeader = req.headers.range;

  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('Accept-Ranges', 'bytes');

  if (rangeHeader) {
    const match = /^bytes=(\d+)-(\d*)$/.exec(String(rangeHeader).trim());
    if (!match || Number(match[1]) >= stat.size) {
      res.statusCode = 416;
      res.setHeader('Content-Range', `bytes */${stat.size}`);
      res.end();
      return;
    }
    const start = Number(match[1]);
    const requestedEnd = match[2] ? Number(match[2]) : stat.size - 1;
    const end = Math.min(requestedEnd, stat.size - 1);
    if (end < start) {
      return sendJson(res, 416, { error: 'Invalid media range.' });
    }
    res.statusCode = 206;
    res.setHeader('Content-Type', contentType);
    res.setHeader('Content-Range', `bytes ${start}-${end}/${stat.size}`);
    res.setHeader('Content-Length', end - start + 1);
    fs.createReadStream(filePath, { start, end }).pipe(res);
    return;
  }

  res.statusCode = 200;
  res.setHeader('Content-Type', contentType);
  res.setHeader('Content-Length', stat.size);
  fs.createReadStream(filePath).pipe(res);
}

function readManifest() {
  if (!fs.existsSync(MANIFEST_PATH)) return [];
  return fs
    .readFileSync(MANIFEST_PATH, 'utf8')
    .split(/\r?\n/)
    .filter((line) => line.trim())
    .map((line) => JSON.parse(line));
}

function publicRow(row) {
  const out = {};
  for (const [key, value] of Object.entries(row)) {
    if (key !== 'embedding' && key !== 'plot' && key !== 'neighbors') {
      out[key] = value;
    }
  }
  out.neighbors = (row.neighbors || []).map((neighbor) => {
    const clean = {};
    for (const [k, v] of Object.entries(neighbor)) {
      if (k !== 'path') clean[k] = v;
    }
    return clean;
  });
  return out;
}

function buildArchiveEvaluation() {
  const report = JSON.parse(fs.readFileSync(path.join(ARCHIVE_DIR, 'evaluation.json'), 'utf8'));
  const clips = readManifest();
  const rows = clips.map((clip, index) => {
    const row = report.clips[index];
    const pad = String(index).padStart(6, '0');
    const videoPath = path.join(TESTING_DIR, clip.path);
    const posePath = path.join(ARCHIVE_DIR, 'pose', `${pad}.jpg`);
    const telemetryPath = path.join(ARCHIVE_DIR, 'telemetry', `${pad}.json`);
    return {
      ...publicRow(row),
      index,
      video: fs.existsSync(videoPath) ? `/media/${index}/video` : null,
      pose: fs.existsSync(posePath) ? `/media/${index}/pose` : null,
      telemetry: fs.existsSync(telemetryPath) ? `/media/${index}/telemetry` : null,
    };
  });
  return {
    summary: report.summary,
    clips: rows,
    test_manifest: fs.existsSync(MANIFEST_PATH) ? '/downloads/test.jsonl' : null,
  };
}

function serveArchiveFallback(req, res, targetPath) {
  if (req.method !== 'GET') {
    return sendJson(res, 503, {
      error: 'Live GPU inference requires COURT_LAB_BACKEND_URL pointing to your Modal worker (see deploy/README.md).',
    });
  }
  if (targetPath === '/api/evaluation') {
    return sendJson(res, 200, buildArchiveEvaluation());
  }
  if (targetPath === '/api/uploads') {
    return sendJson(res, 200, []);
  }
  if (targetPath === '/api/held-out-uploads') {
    return sendJson(res, 200, {});
  }
  if (targetPath === '/downloads/test.jsonl') {
    return sendFile(res, req, MANIFEST_PATH, 'application/x-ndjson; charset=utf-8');
  }
  if (targetPath === '/downloads/evaluation.json') {
    return sendFile(res, req, path.join(ARCHIVE_DIR, 'evaluation.json'), 'application/json; charset=utf-8');
  }
  if (targetPath === '/media/map') {
    return sendFile(res, req, path.join(ARCHIVE_DIR, 'held-out-embeddings.png'));
  }

  const mediaMatch = /^\/media\/([0-9]{1,5})\/(video|playback|pose|plot|telemetry)$/.exec(targetPath);
  if (mediaMatch) {
    const index = Number(mediaMatch[1]);
    const asset = mediaMatch[2];
    const clips = readManifest();
    if (index < clips.length) {
      const pad = String(index).padStart(6, '0');
      if (asset === 'video' || asset === 'playback') {
        return sendFile(res, req, path.join(TESTING_DIR, clips[index].path), 'video/mp4');
      }
      if (asset === 'pose') {
        return sendFile(res, req, path.join(ARCHIVE_DIR, 'pose', `${pad}.jpg`));
      }
      if (asset === 'plot') {
        return sendFile(res, req, path.join(ARCHIVE_DIR, 'plots', `${pad}.png`));
      }
      if (asset === 'telemetry') {
        return sendFile(res, req, path.join(ARCHIVE_DIR, 'telemetry', `${pad}.json`), 'application/json; charset=utf-8');
      }
    }
  }
  return sendJson(res, 404, { error: 'File not found.' });
}

function isLargeMediaRedirect(targetPath) {
  return (
    /^\/media\/[0-9]{1,5}\/(video|playback)$/.test(targetPath) ||
    /^\/api\/jobs\/[0-9a-f]{32}\/(playback|input\.mp4)$/.test(targetPath)
  );
}

async function readRequestBody(req) {
  const chunks = [];
  for await (const chunk of req) {
    chunks.push(chunk);
  }
  return Buffer.concat(chunks);
}

module.exports = async function handler(req, res) {
  const parsed = new URL(req.url, 'http://localhost');
  const rewrittenPath = req.query?.path || parsed.searchParams.get('path') || parsed.pathname;
  const targetPath = String(rewrittenPath).startsWith('/') ? String(rewrittenPath) : `/${rewrittenPath}`;
  if (!/^\/(api|media|downloads)(\/|$)/.test(targetPath) || targetPath.includes('..')) {
    return sendJson(res, 404, { error: 'Not found.' });
  }

  const extraParams = new URLSearchParams(parsed.searchParams);
  extraParams.delete('path');
  const queryString = extraParams.toString();
  const fullTargetPath = queryString ? `${targetPath}?${queryString}` : targetPath;

  const backendUrl = normalizeBackendUrl(process.env.COURT_LAB_BACKEND_URL);
  if (!backendUrl) {
    return serveArchiveFallback(req, res, targetPath);
  }

  if (req.method === 'GET' && isLargeMediaRedirect(targetPath)) {
    res.statusCode = 307;
    res.setHeader('Location', `${backendUrl}${fullTargetPath}`);
    res.setHeader('Cache-Control', 'no-store');
    res.end();
    return;
  }

  try {
    const forwardHeaders = {};
    for (const key of ['content-type', 'x-dashboard-request', 'x-clip-name', 'range']) {
      if (req.headers[key]) forwardHeaders[key] = req.headers[key];
    }
    const init = { method: req.method, headers: forwardHeaders };
    if (req.method !== 'GET' && req.method !== 'HEAD') {
      init.body = await readRequestBody(req);
    }

    const upstream = await fetch(`${backendUrl}${fullTargetPath}`, init);
    res.statusCode = upstream.status;
    for (const header of ['content-type', 'content-disposition', 'cache-control', 'accept-ranges', 'content-range']) {
      const value = upstream.headers.get(header);
      if (value) res.setHeader(header, value);
    }
    const buffer = Buffer.from(await upstream.arrayBuffer());
    res.setHeader('Content-Length', buffer.length);
    res.end(buffer);
  } catch (error) {
    if (req.method === 'GET') {
      const fallbackTargets = new Set(['/api/evaluation', '/media/map', '/downloads/test.jsonl', '/downloads/evaluation.json']);
      if (fallbackTargets.has(targetPath) || /^\/media\/[0-9]{1,5}\/(video|playback|pose|plot)$/.test(targetPath)) {
        return serveArchiveFallback(req, res, targetPath);
      }
    }
    return sendJson(res, 502, { error: `Cloud GPU backend unreachable: ${error.message}` });
  }
};
