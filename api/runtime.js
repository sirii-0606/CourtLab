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

module.exports = function handler(req, res) {
  const backendUrl = normalizeBackendUrl(process.env.PITCHLAB_BACKEND_URL || process.env.CRICKETLAB_BACKEND_URL);
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.setHeader('Cache-Control', 'no-store');
  res.statusCode = 200;
  res.end(JSON.stringify({
    mode: backendUrl ? 'cloud' : 'archive',
    product: 'PitchLab',
    backendUrl,
    maxUploadBytes: 200 * 1024 * 1024,
  }));
};
