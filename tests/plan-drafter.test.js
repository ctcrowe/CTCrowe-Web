const test = require('node:test');
const assert = require('node:assert/strict');
const { generateLayout } = require('../js/layout-generator.js');
const { draftLayout, renderDraft, rectsOverlap } = require('../js/plan-drafter.js');

const SEEDS = Array.from({ length: 200 }, (_, i) => i + 1);
const drafts = SEEDS.map(s => draftLayout(generateLayout(s)));
const EPS = 1e-6;

test('every main-floor bedroom, bath and laundry has one door, from the hall', () => {
  for (const d of drafts) {
    const hall = d.rooms.find(r => r.type === 'hall');
    for (const r of d.rooms.filter(r => (r.zone === 'private' || r.zone === 'service') && !r.lower)) {
      const doors = d.openings.filter(o => o.kind === 'door' && o.rooms.some(x => x.id === r.id));
      assert.equal(doors.length, 1, `seed ${d.seed}: ${r.name} has ${doors.length} doors`);
      assert.ok(doors[0].rooms.some(x => x.id === hall.id), `seed ${d.seed}: ${r.name} door is not on the hall`);
      assert.ok(doors[0].b - doors[0].a >= 2 - EPS, `seed ${d.seed}: ${r.name} door narrower than 2'`);
    }
  }
});

test('every room can be reached from the front door', () => {
  for (const d of drafts) {
    const entry = d.openings.filter(o => o.kind === 'entry');
    assert.equal(entry.length, 1, `seed ${d.seed}: ${entry.length} front doors`);
    const seen = new Set([entry[0].rooms[0].id]);
    let grew = true;
    while (grew) {
      grew = false;
      for (const o of d.openings) {
        if (o.rooms.length !== 2 || o.kind === 'window') continue;
        const [a, b] = o.rooms.map(x => x.id);
        if (seen.has(a) !== seen.has(b)) { seen.add(a); seen.add(b); grew = true; }
      }
    }
    const missing = d.rooms.filter(r => !seen.has(r.id)).map(r => r.name);
    assert.deepEqual(missing, [], `seed ${d.seed}: unreachable rooms`);
  }
});

test('openings sit inside the wall of every room they open into', () => {
  for (const d of drafts) {
    for (const o of d.openings) {
      for (const { id, side } of o.rooms) {
        const [s0, s1] = d.rooms[id].faces[side].span;
        assert.ok(o.a >= s0 - EPS && o.b <= s1 + EPS && o.b > o.a, `seed ${d.seed}: ${o.kind} outside ${d.rooms[id].name}`);
      }
    }
  }
});

test('the front door faces a street (Parker St south or California St west)', () => {
  for (const d of drafts) {
    const entry = d.openings.find(o => o.kind === 'entry');
    const room = d.rooms[entry.rooms[0].id];
    assert.equal(room.zone, 'public', `seed ${d.seed}: front door opens into ${room.name}`);
  }
  const street = drafts.filter(d => ['S', 'W'].includes(d.openings.find(o => o.kind === 'entry').exterior)).length;
  assert.equal(street, drafts.length, 'some front doors are not on a street side');
});

test('every room gets its furniture and fixtures', () => {
  const need = {
    primary: ['bed'], bedroom: ['bed'], living: ['sofa'], 'kitchen-living': ['counter', 'sofa'],
    kitchen: ['counter'], dining: ['table'], bath: ['tub', 'toilet', 'vanity'], laundry: ['washer'],
  };
  for (const d of drafts) {
    for (const r of d.rooms) {
      for (const kind of need[r.type] || []) {
        assert.ok(r.furniture.some(it => it.kind.startsWith(kind)), `seed ${d.seed}: no ${kind} in ${r.name}`);
      }
    }
  }
});

test('furniture stays inside its room, clear of other furniture and door swings', () => {
  for (const d of drafts) {
    const swings = d.openings.filter(o => o.swing).map(o => {
      const room = d.rooms[o.swing.room], f = room.faces[o.swing.side];
      const n0 = f.face, n1 = f.face + f.dir * o.swing.width;
      return f.orient === 'h'
        ? { room: room.id, x0: o.a, x1: o.b, y0: Math.min(n0, n1), y1: Math.max(n0, n1) }
        : { room: room.id, x0: Math.min(n0, n1), x1: Math.max(n0, n1), y0: o.a, y1: o.b };
    });
    for (const r of d.rooms) {
      const I = r.interior;
      r.furniture.forEach((it, i) => {
        const b = it.body;
        assert.ok(b.x0 >= I.x0 - EPS && b.x1 <= I.x1 + EPS && b.y0 >= I.y0 - EPS && b.y1 <= I.y1 + EPS,
          `seed ${d.seed}: ${it.kind} outside ${r.name}`);
        for (const other of r.furniture.slice(i + 1)) {
          assert.ok(!rectsOverlap(b, other.body), `seed ${d.seed}: ${it.kind} overlaps ${other.kind} in ${r.name}`);
        }
        for (const s of swings.filter(s => s.room === r.id)) {
          assert.ok(!rectsOverlap(b, s), `seed ${d.seed}: ${it.kind} blocks a door in ${r.name}`);
        }
      });
    }
  }
});

test('beds never sit against the wall with the door', () => {
  for (const d of drafts) {
    for (const r of d.rooms.filter(r => r.type === 'primary' || r.type === 'bedroom')) {
      const bed = r.furniture.find(it => it.kind === 'bed');
      const doorSide = d.openings.find(o => o.kind === 'door' && o.rooms.some(x => x.id === r.id))
        .rooms.find(x => x.id === r.id).side;
      assert.notEqual(bed.side, doorSide, `seed ${d.seed}: bed on the door wall in ${r.name}`);
    }
  }
});

test('renderDraft draws double-line walls in the drawing style, with no bad numbers', () => {
  const svg = renderDraft(drafts[0]);
  assert.ok(!/NaN|undefined|Infinity/.test(svg), 'bad number in SVG');
  assert.match(svg, /class="draft-wall" fill="none" stroke="#666666" stroke-width="0.158"/);
  assert.ok(!/class="room zone-/.test(svg), 'old colored room blocks should be gone');
  for (const kind of ['draft-door', 'draft-swing', 'draft-window', 'draft-furniture', 'draft-labels']) {
    assert.ok(svg.includes(kind), `missing ${kind}`);
  }
  // Labels follow the drawing's convention: uppercase italic Arial Narrow.
  assert.match(svg, /font-style="italic"/);
  assert.ok(svg.includes('PRIMARY BEDROOM'));
  assert.ok(!renderDraft(drafts[0], { labels: false }).includes('draft-labels'));
});

test('the fireplace is drafted, with windows, doors and furniture clear of it', () => {
  for (const d of drafts) {
    const fp = d.openings.filter(o => o.kind === 'fireplace');
    assert.equal(fp.length, 1, `seed ${d.seed}: ${fp.length} fireplaces`);
    const f = fp[0];
    for (const o of d.openings) {
      if (o === f || o.exterior !== 'N') continue;
      assert.ok(o.b <= f.a + EPS || o.a >= f.b - EPS, `seed ${d.seed}: ${o.kind} overlaps the fireplace`);
    }
    const room = d.rooms[f.rooms[0].id];
    const hearth = { x0: f.a, x1: f.b, y0: room.interior.y0, y1: room.interior.y0 + 1.67 };
    for (const it of room.furniture) assert.ok(!rectsOverlap(it.body, hearth), `seed ${d.seed}: ${it.kind} on the hearth`);
  }
  const svg = renderDraft(drafts[0]);
  assert.match(svg, /class="draft-fireplace"/);
  assert.match(svg, /fill="url\(#fp-hatch\)"/);
});

test('walls, windows and doors follow the L-shaped footprint (nothing inside the stair corner)', () => {
  const inNotch = (x, y) => x < 7.5 - 1e-6 && y > 13 + 1e-6;
  for (const d of drafts.slice(0, 60)) {
    assert.equal(d.rooms.some(r => r.type === 'outside'), false, 'the stair corner is not a room');
    const svg = renderDraft(d, { labels: false });
    const wall = svg.match(/class="draft-wall"[^>]*d="([^"]+)"/)[1];
    for (const [, x, y] of wall.matchAll(/[ML](-?[\d.]+) (-?[\d.]+)/g)) {
      assert.ok(!inNotch(+x, +y), `seed ${d.seed}: wall point (${x}, ${y}) inside the stair corner`);
    }
    for (const o of d.openings) {
      const r = d.rooms[o.rooms[0].id];
      const mid = (o.a + o.b) / 2;
      const [x, y] = o.orient === 'h' ? [mid, (o.faces[0] + o.faces[1]) / 2] : [(o.faces[0] + o.faces[1]) / 2, mid];
      assert.ok(!inNotch(x, y), `seed ${d.seed}: ${o.kind} of ${r.name} inside the stair corner`);
    }
    const entry = d.openings.find(o => o.kind === 'entry');
    assert.ok(entry.exterior === 'S' || entry.exterior === 'W');
  }
});

test('the stair is drafted with treads and UP, and the upstairs renders dashed', () => {
  const svg = renderDraft(drafts[0]);
  assert.match(svg, /class="draft-stair"/);
  assert.match(svg, />UP</);
  const { UPPER } = require('../js/layout-generator.js');
  const up = require('../js/plan-drafter.js').renderUpper(UPPER);
  assert.match(up, /stroke-dasharray/);
  assert.match(up, /SECOND FLOOR ABOVE/);
  assert.ok(!/NaN|undefined/.test(up));
});

test('lower-wing rooms open from the foot of the stair down or from the room next to them', () => {
  for (const d of drafts) {
    const stair = d.rooms.find(r => r.type === 'stair');
    for (const r of d.rooms.filter(q => q.lower)) {
      const doors = d.openings.filter(o => o.kind === 'door' && o.rooms.some(x => x.id === r.id));
      assert.ok(doors.length >= 1, `seed ${d.seed}: ${r.name} has no door`);
      for (const o of doors) {
        const other = o.rooms.find(x => x.id !== r.id).id;
        assert.ok(other === stair.id || d.rooms[other].lower, `seed ${d.seed}: ${r.name} opens onto the main floor`);
      }
    }
  }
  const svg = renderDraft(drafts[0]);
  assert.match(svg, />DN</);
  assert.match(svg, /½ LEVEL DN/);
});
