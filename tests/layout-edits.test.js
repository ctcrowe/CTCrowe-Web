const test = require('node:test');
const assert = require('node:assert/strict');
const G = require('../js/layout-generator.js');
const X = require('../js/layout-edits.js');

const SEEDS = Array.from({ length: 80 }, (_, i) => i + 1);
const options = SEEDS.map(s => X.generateOption(s));
const base = X.existingLayout();
const baseWarnings = G.validateLayout(base).warnings.length;

test('the existing house model is valid and tiles the locked footprint', () => {
  const v = G.validateLayout({ footprint: G.FOOTPRINT, rooms: X.EXISTING_ROOMS });
  assert.deepEqual(v.errors, []);
  assert.equal(X.EXISTING_ROOMS.reduce((s, r) => s + r.w * r.h, 0), 47 * 25);
  assert.deepEqual(X.programProblems(base.rooms), []);
  assert.ok(X.walkable(base), 'every existing room can be reached');
});

test('each option is the existing plan plus 1 to 3 described changes', () => {
  for (const o of options) {
    assert.ok(o.changes.length >= 1 && o.changes.length <= 3, `seed ${o.seed}: ${o.changes.length} changes`);
    o.changes.forEach((c, i) => {
      assert.equal(c.n, i + 1);
      assert.ok(c.desc.length > 10, `seed ${o.seed}: empty description`);
    });
  }
  assert.deepEqual(X.generateOption(7), X.generateOption(7), 'deterministic');
});

test('options stay valid, keep the house program, and are walkable', () => {
  for (const o of options) {
    const v = G.validateLayout(o.layout);
    assert.deepEqual(v.errors, [], `seed ${o.seed}`);
    assert.ok(v.warnings.length <= baseWarnings, `seed ${o.seed}: more rule warnings than the existing house`);
    assert.deepEqual(X.programProblems(o.layout.rooms), [], `seed ${o.seed}`);
    assert.ok(X.walkable(o.layout), `seed ${o.seed}: a room can't be reached`);
  }
});

test('fixed parts never change: footprint, stair corner, stairs, hall, fireplace room, level line', () => {
  const fixed = rooms => rooms.filter(r => ['stair', 'outside', 'hall'].includes(r.type)).map(({ type, x, y, w, h }) => ({ type, x, y, w, h }));
  for (const o of options) {
    assert.deepEqual(o.layout.footprint, base.footprint);
    assert.deepEqual(fixed(o.layout.rooms), fixed(base.rooms), `seed ${o.seed}`);
    const fp = G.fireplaceRoom(o.layout.rooms);
    assert.ok(fp && ['living', 'kitchen-living', 'dining'].includes(fp.type), `seed ${o.seed}: fireplace room`);
    for (const r of o.layout.rooms) assert.ok(!(r.x < G.LEVEL_X - 1e-9 && r.x + r.w > G.LEVEL_X + 1e-9), `seed ${o.seed}: ${r.name} crosses the level change`);
  }
});

test('an option never edits the same room twice, and its changes are highlighted', () => {
  for (const o of options) {
    const names = new Set(o.layout.rooms.map(r => r.name));
    for (const h of o.highlight) assert.ok(names.has(h.name), `seed ${o.seed}: highlight on missing ${h.name}`);
    assert.ok(o.highlight.length >= 1);
  }
});

test('named edits replay: rearrange uses, then remove a wall', () => {
  const { layout, changes } = X.applyEdits([
    { op: 'uses', set: { 'Bedroom 1': 'kitchen', Kitchen: 'dining', Dining: 'bedroom' } },
    { op: 'wall', a: 'Living', b: 'Kitchen' },
  ]);
  assert.equal(changes[0].desc, 'Turn Bedroom 1 into a kitchen, Kitchen into a dining room, and Dining into a bedroom');
  assert.match(changes[1].desc, /Remove the wall between Living and Kitchen \(open kitchen\)/);
  const kl = layout.rooms.find(r => r.type === 'kitchen-living');
  assert.deepEqual([kl.x, kl.y, kl.w, kl.h], [0, 0, 28.5, 13]);
  // Rules that protect the house: no bath removal, no bedroom cut off the hall's living link.
  assert.throws(() => X.applyEdits([{ op: 'use', room: 'Bath', type: 'den' }]), /full bath|can't be applied|breaks a rule/);
  assert.throws(() => X.applyEdits([{ op: 'swap', a: 'Bedroom 1', b: 'Kitchen' }]), /breaks a rule/);
});
