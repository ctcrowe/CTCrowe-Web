const test = require('node:test');
const assert = require('node:assert/strict');
const M = require('../js/plan-markup.js');
const { generateLayout, validateLayout } = require('../js/layout-generator.js');

test('simplify keeps the ends and drops points along a straight line', () => {
  const line = Array.from({ length: 50 }, (_, i) => [i * 0.2, 3]);
  assert.deepEqual(M.simplify(line), [[0, 3], [49 * 0.2, 3]]);
  const corner = [[0, 0], [1, 0], [2, 0], [2, 1], [2, 2]];
  assert.deepEqual(M.simplify(corner), [[0, 0], [2, 0], [2, 2]]);
});

test('pack and unpack strokes round to 0.05 ft', () => {
  const flat = M.packStroke([[1.234, 5.678], [3.01, 4.99]]);
  assert.deepEqual(flat, [1.25, 5.7, 3, 5]);
  assert.deepEqual(M.unpackStroke(flat), [[1.25, 5.7], [3, 5]]);
});

test('buildMarkup snapshots the plan and keeps notes in order', () => {
  const layout = generateLayout(5);
  const m = M.buildMarkup({
    planKey: 'seed-5', planName: 'Option 5', layout,
    strokes: [[[1, 1], [5, 1], [5, 4]]],
    notes: [{ x: 10.02, y: 3.98, text: 'Make this bedroom bigger' }, { x: 30, y: 20, text: '' }],
    comment: 'Move laundry next to the kitchen',
  });
  assert.equal(m.status, 'open');
  assert.deepEqual(m.notes.map(n => n.n), [1, 2]);
  assert.deepEqual(m.notes[0], { n: 1, x: 10, y: 4, text: 'Make this bedroom bigger' });
  assert.equal(m.strokes.length, 1);
  assert.deepEqual(validateLayout(m.layout).errors, [], 'snapshot rebuilds into a valid layout');
  assert.ok(JSON.stringify(m).length < 256 * 1024, 'fits in one stored document');
  assert.equal(M.isEmpty(m), false);
  assert.equal(M.isEmpty(M.buildMarkup({ planKey: 'x', planName: 'x', layout: null, strokes: [], notes: [], comment: '  ' })), true);
});

test('sanitize drops malformed stored data', () => {
  const s = M.sanitize({
    planKey: 'seed-1', strokes: [[1, 2, 3, 4], ['x', 2, 3, 4], [1, 2]], notes: [{ n: 1, x: 1, y: 2, text: 5 }, { x: 'a' }],
    status: 'hacked', createdAt: 'yesterday', comment: { a: 1 },
  });
  assert.deepEqual(s.strokes, [[1, 2, 3, 4]]);
  assert.deepEqual(s.notes, [{ n: 1, x: 1, y: 2, text: '' }]);
  assert.equal(s.status, 'open');
  assert.equal(s.createdAt, 0);
  assert.equal(s.comment, '');
  assert.equal(M.sanitize(null), null);
  const keys = M.sanitize({ revisionKeys: ['plan-a', 'plan-a', 'bad key', 5], revisionKey: 'plan-b' }).revisionKeys;
  assert.deepEqual(keys, ['plan-a', 'plan-b']);
});

test('markupSvg draws strokes and numbered pins with no bad numbers', () => {
  const svg = M.markupSvg({ strokes: [[0, 0, 4, 4, 8, 0]], notes: [{ n: 3, x: 2, y: 2 }] });
  assert.match(svg, /<path d="M0 0L4 4L8 0"/);
  assert.match(svg, />3<\/text>/);
  assert.ok(!/NaN|undefined/.test(svg));
  assert.match(M.markupSvg({ strokes: [], notes: [] }, { faded: true }), /opacity="0.55"/);
});
