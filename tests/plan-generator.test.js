const test = require('node:test');
const assert = require('node:assert/strict');
const { rng, subdivide } = require('../js/plan-generator.js');

test('rng: same seed gives the same sequence, values in [0, 1)', () => {
  const a = rng(123), b = rng(123);
  for (let i = 0; i < 100; i++) {
    const v = a();
    assert.equal(v, b());
    assert.ok(v >= 0 && v < 1);
  }
});

test('subdivide: deterministic for a given seed', () => {
  assert.deepEqual(subdivide(1200, 600, 7), subdivide(1200, 600, 7));
  assert.notDeepEqual(subdivide(1200, 600, 7), subdivide(1200, 600, 8));
});

for (const seed of [1, 42, 999, 31337]) {
  test(`subdivide: rooms tile the whole area with no gaps or overlaps (seed ${seed})`, () => {
    const W = 1400, H = 700, minRoom = 90;
    const { rooms, walls } = subdivide(W, H, seed, { minRoom });
    const area = rooms.reduce((s, r) => s + r.w * r.h, 0);
    assert.equal(area, W * H);
    for (const r of rooms) {
      assert.ok(r.x >= 0 && r.y >= 0 && r.x + r.w <= W && r.y + r.h <= H, 'room out of bounds');
      assert.ok(r.w >= minRoom && r.h >= minRoom, `room smaller than minRoom: ${r.w}x${r.h}`);
    }
    for (let i = 0; i < rooms.length; i++) {
      for (let j = i + 1; j < rooms.length; j++) {
        const a = rooms[i], b = rooms[j];
        const overlap = a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
        assert.ok(!overlap, 'rooms overlap');
      }
    }
    // A binary split tree with n leaves has n - 1 splits.
    assert.equal(walls.length, rooms.length - 1);
  });
}

test('subdivide: tiny area is a single room', () => {
  const { rooms, walls } = subdivide(100, 100, 5, { minRoom: 90 });
  assert.deepEqual(rooms, [{ x: 0, y: 0, w: 100, h: 100 }]);
  assert.equal(walls.length, 0);
});
