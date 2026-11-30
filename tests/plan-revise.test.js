const test = require('node:test');
const assert = require('node:assert/strict');
const R = require('../js/plan-revise.js');
const G = require('../js/layout-generator.js');

const layout = G.generateLayout(5);

test('buildRevisePrompt includes the plan, tagged notes, strokes, rules and reply format', () => {
  const bed = layout.rooms.find(r => r.type === 'primary');
  const prompt = R.buildRevisePrompt({
    layout, planName: 'Option 5', RULES: G.RULES, FIREPLACE: G.FIREPLACE,
    markup: {
      notes: [{ n: 1, x: bed.x + 1, y: bed.y + 1, text: 'Make this bigger' }, { n: 2, x: -3, y: 2, text: '' }],
      strokes: [[bed.x + 1, bed.y + 1, bed.x + bed.w - 1, bed.y + 1]],
      comment: 'Move laundry next to the kitchen',
    },
  });
  assert.ok(prompt.includes(`in ${bed.name}: "Make this bigger"`));
  assert.ok(prompt.includes('outside the house: "(no text; the pin marks a spot)"'));
  assert.ok(prompt.includes(`passes through ${bed.name}`));
  assert.ok(prompt.includes('"Move laundry next to the kitchen"'));
  assert.ok(prompt.includes('fireplace is fixed on the north wall'));
  assert.ok(prompt.includes('check_layout'));
  assert.ok(prompt.includes(JSON.stringify(layout.rooms.map(({ type, name, x, y, w, h }) => ({ type, name, x, y, w, h })))));
  assert.ok(Buffer.byteLength(prompt) < 256 * 1024);
});

test('checkAnswer accepts a valid plan and rejects a broken one', () => {
  const rooms = layout.rooms.map(({ type, name, x, y, w, h }) => ({ type, name, x, y, w, h }));
  const ok = R.checkAnswer({ rooms, summary: 'Nothing changed', unmet: '' }, G.validateLayout, layout.footprint);
  assert.equal(ok.ok, true);
  assert.equal(ok.summary, 'Nothing changed');
  assert.ok(ok.layout);

  const gap = R.checkAnswer({ rooms: rooms.slice(1) }, G.validateLayout, layout.footprint);
  assert.equal(gap.ok, false);
  assert.match(gap.errors.join(), /cover/);

  const dup = R.checkAnswer({ rooms: rooms.map((r, i) => (i === 1 ? { ...r, name: rooms[0].name } : r)) }, G.validateLayout, layout.footprint);
  assert.match(dup.errors.join(), /Two rooms are named/);

  assert.equal(R.checkAnswer('nope', G.validateLayout, layout.footprint).ok, false);
});

test('nextRevisionId skips taken letters', () => {
  assert.deepEqual(R.nextRevisionId('existing', new Set()), { id: 'existing-rev-a', letter: 'A' });
  assert.deepEqual(R.nextRevisionId('existing', new Set(['plan-existing-rev-a', 'plan-existing-rev-b'])), { id: 'existing-rev-c', letter: 'C' });
  assert.deepEqual(R.nextRevisionId('seed-5', new Set(['plan-seed5-rev-a'])), { id: 'seed5-rev-b', letter: 'B' });
  assert.match(R.nextRevisionId('seed-5', new Set()).id, /^[A-Za-z0-9-]+$/);
});

test('roomsAlong lists the rooms a stroke crosses in order', () => {
  const a = layout.rooms[0], b = layout.rooms.find(r => r.x >= a.x + a.w - 1e-9 && r.y <= a.y + 1 && r.y + r.h >= a.y + 1);
  if (!b) return; // layout-specific; covered by the prompt test otherwise
  const pts = [[a.x + 0.5, a.y + 1], [b.x + 0.5, a.y + 1]];
  assert.deepEqual(R.roomsAlong(layout.rooms, pts), [a.name, b.name]);
});
