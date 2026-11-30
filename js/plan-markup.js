// Plan markups: red-pen strokes and numbered notes drawn over a plan, in feet.
// A submitted markup is saved (with a snapshot of the plan it was drawn on) for a
// Claude Code session to read and answer with a revised plan.
//
// Stored markup document (collection "markups"):
//   { planKey, planName, layout | null, strokes: [[x0, y0, x1, y1, ...], ...],
//     notes: [{ n, x, y, text }], comment, status: 'open' | 'resolved' | 'declined',
//     createdAt, response?, revisionKeys?: ['plan-<id>', ...] (or a single revisionKey) }
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.PlanMarkup = api;
})(typeof self !== 'undefined' ? self : this, function () {
  const RED = '#d0312d';
  const LIMITS = { strokes: 200, pointsPerStroke: 400, notes: 50, noteText: 500, comment: 2000 };

  const round = v => Math.round(v * 20) / 20; // 0.05 ft

  // Ramer-Douglas-Peucker: drop points within `tol` feet of the simplified line.
  function simplify(points, tol = 0.1) {
    if (points.length < 3) return points.slice();
    const [a, b] = [points[0], points[points.length - 1]];
    let maxD = -1, idx = 0;
    for (let i = 1; i < points.length - 1; i++) {
      const p = points[i];
      const dx = b[0] - a[0], dy = b[1] - a[1];
      const len = Math.hypot(dx, dy);
      const d = len ? Math.abs(dy * p[0] - dx * p[1] + b[0] * a[1] - b[1] * a[0]) / len : Math.hypot(p[0] - a[0], p[1] - a[1]);
      if (d > maxD) { maxD = d; idx = i; }
    }
    if (maxD <= tol) return [a, b];
    return simplify(points.slice(0, idx + 1), tol).slice(0, -1).concat(simplify(points.slice(idx), tol));
  }

  // [[x, y], ...] -> [x0, y0, x1, y1, ...] rounded to 0.05 ft (compact for storage).
  function packStroke(points) {
    return simplify(points).slice(0, LIMITS.pointsPerStroke).flatMap(([x, y]) => [round(x), round(y)]);
  }
  function unpackStroke(flat) {
    const out = [];
    for (let i = 0; i + 1 < flat.length; i += 2) out.push([flat[i], flat[i + 1]]);
    return out;
  }

  // The plan snapshot saved with a markup: just what's needed to rebuild it.
  function layoutSnapshot(layout) {
    if (!layout) return null;
    return {
      seed: layout.seed ?? null,
      footprint: { ...layout.footprint },
      program: layout.program ? { ...layout.program } : null,
      rooms: layout.rooms.map(r => ({ type: r.type, name: r.name, x: r.x, y: r.y, w: r.w, h: r.h })),
    };
  }

  function buildMarkup({ planKey, planName, layout, strokes, notes, comment }) {
    return {
      planKey: String(planKey),
      planName: String(planName).slice(0, 80),
      layout: layoutSnapshot(layout),
      strokes: strokes.slice(0, LIMITS.strokes).map(packStroke).filter(s => s.length >= 4),
      notes: notes.slice(0, LIMITS.notes).map((n, i) => ({ n: i + 1, x: round(n.x), y: round(n.y), text: String(n.text || '').slice(0, LIMITS.noteText) })),
      comment: String(comment || '').slice(0, LIMITS.comment),
      status: 'open',
      createdAt: Date.now(),
    };
  }

  function isEmpty(m) {
    return !m.strokes.length && !m.notes.length && !m.comment.trim();
  }

  // Stored markups come from shared storage: keep only well-formed numbers and strings.
  function sanitize(doc) {
    if (!doc || typeof doc !== 'object') return null;
    const num = v => typeof v === 'number' && Number.isFinite(v);
    const strokes = Array.isArray(doc.strokes)
      ? doc.strokes.filter(s => Array.isArray(s) && s.length >= 4 && s.every(num)).slice(0, LIMITS.strokes) : [];
    const notes = Array.isArray(doc.notes)
      ? doc.notes.filter(n => n && num(n.x) && num(n.y)).slice(0, LIMITS.notes)
        .map((n, i) => ({ n: num(n.n) ? n.n : i + 1, x: n.x, y: n.y, text: typeof n.text === 'string' ? n.text : '' })) : [];
    const str = v => (typeof v === 'string' ? v : '');
    return {
      planKey: str(doc.planKey), planName: str(doc.planName), layout: doc.layout || null, strokes, notes,
      comment: str(doc.comment), status: ['open', 'resolved', 'declined'].includes(doc.status) ? doc.status : 'open',
      createdAt: num(doc.createdAt) ? doc.createdAt : 0, response: str(doc.response),
      revisionKeys: [...(Array.isArray(doc.revisionKeys) ? doc.revisionKeys : []), doc.revisionKey]
        .filter(k => typeof k === 'string' && /^plan-[A-Za-z0-9_-]+$/.test(k)).filter((k, i, a) => a.indexOf(k) === i).slice(0, 10),
    };
  }

  const n3 = v => +(+v).toFixed(3);

  // SVG for strokes and note pins. Notes render as numbered red circles.
  function markupSvg({ strokes = [], notes = [] }, { faded = false } = {}) {
    const op = faded ? ' opacity="0.55"' : '';
    const paths = strokes.map(flat => {
      const pts = Array.isArray(flat[0]) ? flat : unpackStroke(flat);
      if (pts.length < 2) return '';
      return 'M' + pts.map(([x, y]) => `${n3(x)} ${n3(y)}`).join('L');
    }).join('');
    const pins = notes.map(n =>
      `<g class="markup-pin"><circle cx="${n3(n.x)}" cy="${n3(n.y)}" r="0.85" fill="${RED}"/>` +
      `<text x="${n3(n.x)}" y="${n3(n.y + 0.36)}" font-size="1.05" font-weight="700" fill="#ffffff" text-anchor="middle" font-family="Arial, sans-serif">${Number(n.n) || ''}</text></g>`).join('');
    return `<g class="markup${faded ? ' markup-sent' : ''}"${op}>` +
      (paths ? `<path d="${paths}" fill="none" stroke="${RED}" stroke-width="0.18" stroke-linecap="round" stroke-linejoin="round"/>` : '') +
      pins + '</g>';
  }

  return { RED, LIMITS, simplify, packStroke, unpackStroke, layoutSnapshot, buildMarkup, isEmpty, sanitize, markupSvg };
});
