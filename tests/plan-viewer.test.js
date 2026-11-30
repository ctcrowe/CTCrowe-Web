const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { formatFeetInches, zoomViewBox, fitViewBox, parseViewBox } = require('../js/plan-viewer.js');

const SVG = fs.readFileSync(path.join(__dirname, '..', 'house', '1603-parker-existing.svg'), 'utf8');

// Collect every absolute M/L point of the paths with a given class.
function layerBounds(cls) {
  const xs = [], ys = [];
  const pathRe = new RegExp(`<path class="${cls}"[^>]*? d="([^"]+)"`, 'g');
  for (const [, d] of SVG.matchAll(pathRe)) {
    for (const [, x, y] of d.matchAll(/[ML](-?[\d.]+) (-?[\d.]+)/g)) { xs.push(+x); ys.push(+y); }
  }
  return { n: xs.length, minX: Math.min(...xs), maxX: Math.max(...xs), minY: Math.min(...ys), maxY: Math.max(...ys) };
}

// ── helpers ──
test('formatFeetInches', () => {
  assert.equal(formatFeetInches(0), `0'-0"`);
  assert.equal(formatFeetInches(12.5), `12'-6"`);
  assert.equal(formatFeetInches(47), `47'-0"`);
  assert.equal(formatFeetInches(2 + 10 / 12), `2'-10"`);
  assert.equal(formatFeetInches(11.999), `12'-0"`);   // rounds up into the next foot
  assert.equal(formatFeetInches(-0.25), `-0'-3"`);
});

test('zoomViewBox keeps the zoom point fixed and clamps', () => {
  const vb = { x: 0, y: 0, w: 100, h: 50 };
  const z = zoomViewBox(vb, 2, 40, 20);
  assert.equal(z.w, 50); assert.equal(z.h, 25);
  // The point (40, 20) is at the same fraction of the view before and after.
  assert.equal((40 - z.x) / z.w, (40 - vb.x) / vb.w);
  assert.equal((20 - z.y) / z.h, (20 - vb.y) / vb.h);
  assert.equal(zoomViewBox(vb, 1000, 0, 0).w, 4);     // min width
  assert.equal(zoomViewBox(vb, 0.001, 0, 0).w, 600);  // max width
});

test('fitViewBox matches viewport aspect and contains the content', () => {
  const box = { x: -10, y: -5, w: 100, h: 20 };
  for (const [vw, vh] of [[1000, 500], [400, 800]]) {
    const f = fitViewBox(box, vw, vh);
    assert.ok(Math.abs(f.w / f.h - vw / vh) < 1e-9);
    assert.ok(f.x <= box.x && f.y <= box.y && f.x + f.w >= box.x + box.w && f.y + f.h >= box.y + box.h);
  }
});

test('parseViewBox', () => {
  assert.deepEqual(parseViewBox('-27.752 -30.242 136.745 78.249'), { x: -27.752, y: -30.242, w: 136.745, h: 78.249 });
});

// ── the converted drawing ──
test('plan SVG declares feet and has a viewBox', () => {
  assert.match(SVG, /<svg [^>]*data-units="ft"/);
  const vb = parseViewBox(SVG.match(/viewBox="([^"]+)"/)[1]);
  assert.ok(vb.w > 100 && vb.w < 160 && vb.h > 60 && vb.h < 100, `unexpected size ${vb.w} x ${vb.h} ft`);
});

test('plan SVG has every layer the viewer toggles', () => {
  for (const cls of ['plan-heavy', 'plan-medium', 'plan-fine', 'fill', 'site', 'notes']) {
    assert.ok(SVG.includes(`class="${cls}"`), `missing layer ${cls}`);
  }
});

test('house walls are 47 ft x 25 ft from the NW corner origin (scale check)', () => {
  // The dimension strings say the house is 47'-0" east-west and 25'-0" north-south.
  // If the 10/11 print-scale correction or the origin were wrong, this would be off by feet.
  const b = layerBounds('plan-heavy');
  assert.ok(b.n > 100, 'no heavy wall lines found');
  const near = (a, e) => Math.abs(a - e) < 0.35;
  assert.ok(near(b.minX, 0) && near(b.maxX, 47), `walls span x ${b.minX}..${b.maxX}`);
  assert.ok(near(b.maxY, 25), `south wall at y ${b.maxY}`);
  // The north wall is at y = 0; a small box on that wall projects about 1'-1" past it.
  assert.ok(b.minY > -1.5 && b.minY <= 0, `walls span y ${b.minY}..${b.maxY}`);
});

test('plan SVG keeps dimension labels and drops the title block', () => {
  for (const label of [`47' - 0"`, `50' - 0"`, `25' - 0"`, 'PARKER STREET', 'CALIFORNIA STREET', 'GARAGE']) {
    assert.ok(SVG.includes(label.replace(/"/g, '&quot;')) || SVG.includes(label), `missing label ${label}`);
  }
  assert.ok(!SVG.includes('FLOOR PLAN'), 'title block text should be removed');
});

test('house/index.html embeds the current SVG (run `node tools/embed-plan.js` after regenerating)', () => {
  const { inlineSvg, embeddedSvg, SVG_FILE, HTML_FILE } = require('../tools/embed-plan.js');
  const embedded = embeddedSvg(fs.readFileSync(HTML_FILE, 'utf8'));
  assert.ok(embedded, 'PLAN-SVG markers missing from house/index.html');
  assert.equal(embedded, inlineSvg(fs.readFileSync(SVG_FILE, 'utf8')), 'embedded SVG is out of date');
});
