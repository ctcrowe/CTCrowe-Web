const test = require('node:test');
const assert = require('node:assert/strict');
const { FOOTPRINT, RULES, generateLayout, feetInches } = require('../js/layout-generator.js');

const SEEDS = Array.from({ length: 300 }, (_, i) => i + 1);

test('same seed gives the same layout', () => {
  assert.deepEqual(generateLayout(42), generateLayout(42));
});

test('every seed produces a valid layout', () => {
  const failed = SEEDS.filter(s => !generateLayout(s).valid);
  assert.deepEqual(failed, [], 'seeds with rooms under the minimum size');
});

test('rooms tile the footprint exactly: in bounds, no overlaps, no gaps', () => {
  for (const seed of SEEDS) {
    const { rooms } = generateLayout(seed);
    const F = FOOTPRINT;
    const area = rooms.reduce((s, r) => s + r.w * r.h, 0);
    assert.ok(Math.abs(area - F.w * F.h) < 1e-6, `seed ${seed}: rooms cover ${area} sf, footprint is ${F.w * F.h}`);
    for (const r of rooms) {
      assert.ok(r.x >= F.x - 1e-9 && r.y >= F.y - 1e-9 && r.x + r.w <= F.x + F.w + 1e-9 && r.y + r.h <= F.y + F.h + 1e-9,
        `seed ${seed}: ${r.name} out of bounds`);
    }
    for (let i = 0; i < rooms.length; i++) for (let j = i + 1; j < rooms.length; j++) {
      const a = rooms[i], b = rooms[j];
      const overlap = a.x < b.x + b.w - 1e-9 && b.x < a.x + a.w - 1e-9 && a.y < b.y + b.h - 1e-9 && b.y < a.y + a.h - 1e-9;
      assert.ok(!overlap, `seed ${seed}: ${a.name} overlaps ${b.name}`);
    }
  }
});

test('walls land on a 6" grid', () => {
  for (const seed of SEEDS.slice(0, 50)) {
    for (const r of generateLayout(seed).rooms) {
      for (const v of [r.x, r.y, r.w, r.h]) assert.ok(Math.abs(v * 2 - Math.round(v * 2)) < 1e-9, `seed ${seed}: ${r.name} has ${v}`);
    }
  }
});

test('program matches the summary and every room meets its minimums', () => {
  for (const seed of SEEDS) {
    const L = generateLayout(seed);
    const count = type => L.rooms.filter(r => r.type === type).length;
    assert.equal(count('primary') + count('bedroom'), L.program.bedrooms);
    assert.equal(count('bath'), L.program.baths);
    assert.equal(count('hall'), 1);
    assert.equal(count('kitchen-living') === 1, L.program.openPlan);
    for (const r of L.rooms) {
      assert.ok(Math.min(r.w, r.h) >= RULES[r.type].minSide, `seed ${seed}: ${r.name} too narrow`);
      assert.ok(r.area >= RULES[r.type].minArea, `seed ${seed}: ${r.name} too small`);
    }
  }
});

test('the hall reaches the public zone; main-floor rooms are on the hall, lower-wing rooms chain from the stair down', () => {
  const { LEVEL_X: LX } = require('../js/layout-generator.js');
  for (const seed of SEEDS) {
    const L = generateLayout(seed);
    const hall = L.rooms.find(r => r.type === 'hall');
    const pub = L.rooms.filter(r => r.zone === 'public');
    const pubMinX = Math.min(...pub.map(r => r.x)), pubMaxX = Math.max(...pub.map(r => r.x + r.w));
    const touches = Math.abs(hall.x - pubMaxX) < 1e-9 || Math.abs(hall.x + hall.w - pubMinX) < 1e-9;
    assert.ok(touches, `seed ${seed}: hall does not meet the public zone`);
    for (const r of L.rooms.filter(r => (r.zone === 'private' || r.zone === 'service') && r.x < LX - 1e-9)) {
      const sharesEdge = Math.abs(r.y + r.h - hall.y) < 1e-9 || Math.abs(r.y - (hall.y + hall.h)) < 1e-9;
      assert.ok(sharesEdge, `seed ${seed}: ${r.name} is not on the hall`);
    }
  }
});

test('the seeds cover every program combination', () => {
  const seen = new Set(SEEDS.map(s => generateLayout(s).summary));
  // bedrooms x baths x kitchen: 2-bed/1-bath and 3-bed/1-or-2-bath, each open or separate.
  assert.ok(seen.size >= 6, `only ${seen.size} distinct programs`);
});

test('feetInches', () => {
  assert.equal(feetInches(12), `12'`);
  assert.equal(feetInches(10.5), `10'-6"`);
  assert.equal(feetInches(3.25), `3'-3"`);
});

test('the hall lines up with one living space for at least 3 ft', () => {
  for (const seed of SEEDS) {
    const L = generateLayout(seed);
    const hall = L.rooms.find(r => r.type === 'hall');
    const best = Math.max(...L.rooms.filter(r => r.zone === 'public').map(r => {
      const touches = Math.abs(r.x + r.w - hall.x) < 1e-9 || Math.abs(hall.x + hall.w - r.x) < 1e-9;
      return touches ? Math.min(r.y + r.h, hall.y + hall.h) - Math.max(r.y, hall.y) : 0;
    }));
    assert.ok(best >= 3, `seed ${seed}: hall meets a living space for only ${best}'`);
  }
});

const { validateLayout } = require('../js/layout-generator.js');

test('validateLayout accepts generated layouts with no warnings', () => {
  for (const seed of SEEDS.slice(0, 100)) {
    const v = validateLayout(generateLayout(seed));
    assert.deepEqual(v.errors, [], `seed ${seed}`);
    assert.deepEqual(v.warnings, [], `seed ${seed}`);
  }
});

test('validateLayout rejects layouts that cannot be drawn', () => {
  const L = generateLayout(4);
  assert.ok(validateLayout(null).errors.length);
  assert.ok(validateLayout({ rooms: [] }).errors.length);
  const gap = { ...L, rooms: L.rooms.slice(1) };
  assert.match(validateLayout(gap).errors.join(), /cover/);
  const overlap = { ...L, rooms: L.rooms.map((r, i) => (i === 0 ? { ...r, w: r.w + 2 } : r)) };
  assert.ok(validateLayout(overlap).errors.length);
  const badType = { ...L, rooms: L.rooms.map((r, i) => (i === 0 ? { ...r, type: 'ballroom' } : r)) };
  assert.ok(validateLayout(badType).errors.length);
  const noHall = { ...L, rooms: L.rooms.map(r => (r.type === 'hall' ? { ...r, type: 'laundry' } : r)) };
  assert.match(validateLayout(noHall).errors.join(), /hall/);
});

test('validateLayout warns about rule breaks but still returns a drawable layout', () => {
  const L = generateLayout(4);
  // Swap two rooms' types so a bath lands in a bedroom-sized slot and vice versa.
  const iBed = L.rooms.findIndex(r => r.type === 'bedroom'), iLaundry = L.rooms.findIndex(r => r.type === 'laundry');
  const rooms = L.rooms.map(r => ({ ...r }));
  [rooms[iBed].type, rooms[iLaundry].type] = [rooms[iLaundry].type, rooms[iBed].type];
  const v = validateLayout({ ...L, rooms });
  assert.deepEqual(v.errors, []);
  assert.ok(v.layout);
  assert.ok(v.warnings.length > 0);
});

const { FIREPLACE, fireplaceRoom } = require('../js/layout-generator.js');

test('every layout keeps the fireplace in a living space that spans the hearth', () => {
  for (const seed of SEEDS) {
    const L = generateLayout(seed);
    assert.deepEqual(L.fixtures[0], FIREPLACE);
    const room = fireplaceRoom(L.rooms);
    assert.ok(room, `seed ${seed}: a wall splits the hearth`);
    assert.ok(['living', 'kitchen-living'].includes(room.type), `seed ${seed}: fireplace opens into ${room.name}`);
  }
});

test('requests put a room type at a point', () => {
  const living = { types: ['living', 'kitchen-living'], x: 25.35, y: 20.6 };
  const kitchen = { types: ['kitchen', 'kitchen-living'], x: 20.9, y: 6.3 };
  for (const [name, require, fireplaceTypes] of [
    ['kitchen north', [kitchen], undefined],
  ]) {
    let found = 0;
    for (let seed = 1; seed <= 40; seed++) {
      const L = generateLayout(seed, { require, fireplaceTypes });
      if (!L.valid) continue;
      found++;
      for (const req of require) {
        const r = L.rooms.find(q => req.x >= q.x && req.x <= q.x + q.w && req.y >= q.y && req.y <= q.y + q.h);
        assert.ok(req.types.includes(r.type), `${name} seed ${seed}: ${r.name} at the point`);
      }
    }
    assert.ok(found >= 10, `${name}: only ${found} of 40 seeds met the request`);
  }
});

const { NOTCH, houseArea } = require('../js/layout-generator.js');

test('the footprint is locked: every layout keeps the exterior stair corner outside', () => {
  for (const seed of SEEDS) {
    const L = generateLayout(seed);
    assert.deepEqual(L.footprint, FOOTPRINT);
    const notch = L.rooms.filter(r => r.type === 'outside');
    assert.equal(notch.length, 1, `seed ${seed}`);
    for (const k of ['x', 'y', 'w', 'h']) assert.equal(notch[0][k], NOTCH[k], `seed ${seed}: stair corner ${k}`);
    assert.equal(houseArea(L.rooms), 47 * 25 - 7.5 * 12, `seed ${seed}: house area`);
  }
});

test('validateLayout rejects footprint changes unless explicitly allowed', () => {
  const L = generateLayout(2);
  const notch = L.rooms.find(r => r.type === 'outside');
  // Fill the stair corner by turning it into a room.
  const filled = { ...L, rooms: L.rooms.map(r => (r === notch ? { ...r, type: 'laundry', name: 'Laundry 2' } : r)) };
  assert.match(validateLayout(filled).errors.join(), /exterior stair corner/);
  // A bigger footprint.
  const bigger = { ...L, footprint: { ...L.footprint, w: 50 }, rooms: [...L.rooms, { type: 'living', name: 'Den', x: 47, y: 0, w: 3, h: 25 }] };
  assert.match(validateLayout(bigger).errors.join(), /footprint is locked/);
  // Explicitly allowed: no lock errors.
  assert.ok(!/locked|stair corner/.test(validateLayout(filled, { allowFootprintChange: true }).errors.join()));
});

const { STAIR, UPPER } = require('../js/layout-generator.js');

test('split level: the stair core stays put, the hall reaches it, and no room crosses the level change', () => {
  const { LEVEL_X: LX, MAIN_HALL } = require('../js/layout-generator.js');
  for (const seed of SEEDS) {
    const L = generateLayout(seed);
    const st = L.rooms.filter(r => r.type === 'stair');
    assert.equal(st.length, 1, `seed ${seed}`);
    for (const k of ['x', 'y', 'w', 'h']) assert.equal(st[0][k], STAIR[k], `seed ${seed}: stair ${k}`);
    const hall = L.rooms.find(r => r.type === 'hall');
    assert.equal(hall.y, MAIN_HALL.y);
    assert.equal(hall.x + hall.w, STAIR.x, `seed ${seed}: hall does not reach the stairs`);
    for (const r of L.rooms) assert.ok(!(r.x < LX - 1e-9 && r.x + r.w > LX + 1e-9), `seed ${seed}: ${r.name} crosses the level change`);
    assert.ok(L.rooms.some(r => r.x >= LX - 1e-9 && r.type !== 'outside'), `seed ${seed}: lower wing is empty`);
    assert.match(L.summary, /\+ 2 up/);
  }
});

test('lower wing: never walk through a bath or laundry, and a bedroom only to its own bath', () => {
  const { LEVEL_X: LX } = require('../js/layout-generator.js');
  for (const seed of SEEDS) {
    const lower = generateLayout(seed).rooms.filter(r => r.x >= LX - 1e-9).sort((a, b) => b.y - a.y);
    for (let i = 0; i + 1 < lower.length; i++) {
      const ok = lower[i].type === 'family' || (['bedroom', 'primary'].includes(lower[i].type) && lower[i + 1].type === 'bath');
      assert.ok(ok, `seed ${seed}: walk through ${lower[i].name} to ${lower[i + 1].name}`);
    }
  }
});

test('validateLayout rejects a moved or missing stair', () => {
  const L = generateLayout(3);
  const moved = { ...L, rooms: L.rooms.map(r => (r.type === 'stair' ? { ...r, type: 'laundry', name: 'Laundry 2' } : r)) };
  assert.match(validateLayout(moved).errors.join(), /stairs .* must stay in place/);
  assert.ok(!/must stay in place/.test(validateLayout(moved, { allowStairMove: true }).errors.join()));
});

test('the upper floor follows the owner\'s sketch: two bedrooms of about 10\' x 11\'', () => {
  const beds = UPPER.rooms.filter(r => r.type === 'bedroom');
  assert.equal(beds.length, 2);
  for (const b of beds) {
    assert.ok(Math.abs(Math.min(b.w, b.h) - 10) <= 1 && Math.abs(Math.max(b.w, b.h) - 11) <= 1, `${b.w} x ${b.h}`);
  }
  assert.equal(UPPER.rooms.filter(r => r.type === 'closet').length, 2, 'two bedroom closets');
  // Rooms tile the upper footprint, which sits inside the house footprint.
  const F = UPPER.footprint;
  assert.equal(UPPER.rooms.reduce((s, r) => s + r.w * r.h, 0), F.w * F.h);
  assert.ok(F.x >= 0 && F.x + F.w <= FOOTPRINT.w && F.y >= 0 && F.y + F.h <= FOOTPRINT.h);
  // Each door sits on a bedroom wall.
  for (const d of UPPER.doors) assert.ok(beds.some(b => d.y === b.y || d.y === b.y + b.h), `door at y ${d.y}`);
});
