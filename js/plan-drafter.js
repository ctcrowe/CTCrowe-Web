// Drafts a generated layout (js/layout-generator.js) as a floor plan in the same
// style as the permit drawing: double-line walls, door swings, cased openings,
// windows, and furniture / fixtures in fine line work.
//
//   draftLayout(layout)  -> { rooms, openings, furniture, labels }   (pure geometry)
//   renderDraft(draft)   -> SVG markup string in feet
//
// Units are feet, origin at the house NW corner (x east, y south).
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.PlanDrafter = api;
})(typeof self !== 'undefined' ? self : this, function () {
  const EXT = 0.5;     // exterior wall thickness (6")
  const INT = 0.375;   // interior wall thickness (4 1/2")
  const JAMB = 0.33;   // wall return beside a door (4")
  const STEP = 0.25;   // furniture search step
  const EPS = 1e-6;

  // Line work matching tools/pdf_to_svg.py output (PDF weights converted to feet).
  const INK = '#666666';
  const W = { wall: 0.158, door: 0.079, fine: 0.04, light: 0.029 };

  const DOOR_WIDTH = { primary: 2.67, bedroom: 2.67, bath: 2.5, laundry: 2.5, family: 2.67, den: 2.67, 'half-bath': 2.33, closet: 2, pantry: 2.5 };
  const WINDOW_WIDTH = { 'kitchen-living': 6, living: 6, kitchen: 3, dining: 4, primary: 4, bedroom: 3.5, bath: 2 };

  const near = (a, b) => Math.abs(a - b) < EPS;
  const overlap1 = (a0, a1, b0, b1) => Math.min(a1, b1) - Math.max(a0, b0);
  const rectsOverlap = (p, q) => overlap1(p.x0, p.x1, q.x0, q.x1) > EPS && overlap1(p.y0, p.y1, q.y0, q.y1) > EPS;
  const n3 = v => +(+v).toFixed(3);

  // ── Geometry ──
  // Split each side of a room into exterior and interior stretches. A stretch is
  // exterior where it lies on the footprint edge or faces an "outside" area (the
  // exterior-stair corner), so walls follow the real L-shaped outline.
  function sideSegments(r, side, outside, F) {
    const horiz = side === 'N' || side === 'S';
    const c = { N: r.y, S: r.y + r.h, W: r.x, E: r.x + r.w }[side];
    const [a0, a1] = horiz ? [r.x, r.x + r.w] : [r.y, r.y + r.h];
    const edge = { N: F.y, S: F.y + F.h, W: F.x, E: F.x + F.w }[side];
    if (near(c, edge)) return [{ a: a0, b: a1, ext: true }];
    const ext = [];
    for (const o of outside) {
      const oc = { N: o.y + o.h, S: o.y, W: o.x + o.w, E: o.x }[side];
      if (!near(oc, c)) continue;
      const [o0, o1] = horiz ? [o.x, o.x + o.w] : [o.y, o.y + o.h];
      const lo = Math.max(a0, o0), hi = Math.min(a1, o1);
      if (hi - lo > EPS) ext.push([lo, hi]);
    }
    ext.sort((p, q) => p[0] - q[0]);
    const segs = [];
    let u = a0;
    for (const [lo, hi] of ext) {
      if (lo - u > EPS) segs.push({ a: u, b: lo, ext: false });
      segs.push({ a: lo, b: hi, ext: true });
      u = hi;
    }
    if (a1 - u > EPS) segs.push({ a: u, b: a1, ext: false });
    return segs;
  }

  // Interior rectangle: inset by the exterior wall wherever any part of a side is exterior.
  function interiorOf(r) {
    const inset = side => (r.segs[side].some(g => g.ext) ? EXT : INT / 2);
    return { x0: r.x + inset('W'), x1: r.x + r.w - inset('E'), y0: r.y + inset('N'), y1: r.y + r.h - inset('S') };
  }

  // Exterior wall faces for an opening on a room side: [outer, inner] coordinates.
  function extFaces(r, side) {
    return { N: [r.y, r.y + EXT], S: [r.y + r.h - EXT, r.y + r.h], W: [r.x, r.x + EXT], E: [r.x + r.w - EXT, r.x + r.w] }[side];
  }

  // Exterior stretches of a side, clipped to the room's interior span.
  function extRanges(r, side) {
    const [s0, s1] = r.faces[side].span;
    return r.segs[side].filter(g => g.ext).map(g => [Math.max(g.a, s0), Math.min(g.b, s1)]).filter(([p, q]) => q - p > EPS);
  }

  // The four interior faces of a room. `orient` is the wall direction:
  // 'h' walls run along x, 'v' walls along y. `dir` points into the room.
  function facesOf(I) {
    return {
      N: { side: 'N', orient: 'h', face: I.y0, dir: 1, span: [I.x0, I.x1], depth: I.y1 - I.y0 },
      S: { side: 'S', orient: 'h', face: I.y1, dir: -1, span: [I.x0, I.x1], depth: I.y1 - I.y0 },
      W: { side: 'W', orient: 'v', face: I.x0, dir: 1, span: [I.y0, I.y1], depth: I.x1 - I.x0 },
      E: { side: 'E', orient: 'v', face: I.x1, dir: -1, span: [I.y0, I.y1], depth: I.x1 - I.x0 },
    };
  }

  // Rect from coordinates along a wall (u) and away from it (n), for a face.
  function uvRect(face, u0, u1, n0, n1) {
    const a = face.face + face.dir * n0, b = face.face + face.dir * n1;
    const [p0, p1] = [Math.min(a, b), Math.max(a, b)];
    return face.orient === 'h' ? { x0: u0, x1: u1, y0: p0, y1: p1 } : { x0: p0, x1: p1, y0: u0, y1: u1 };
  }

  // Shared wall between rooms A and B, from A's point of view.
  function sharedWall(A, B) {
    const tests = [
      [near(A.x + A.w, B.x), 'v', A.x + A.w, 'E', 'W', A.y, A.y + A.h, B.y, B.y + B.h],
      [near(B.x + B.w, A.x), 'v', A.x, 'W', 'E', A.y, A.y + A.h, B.y, B.y + B.h],
      [near(A.y + A.h, B.y), 'h', A.y + A.h, 'S', 'N', A.x, A.x + A.w, B.x, B.x + B.w],
      [near(B.y + B.h, A.y), 'h', A.y, 'N', 'S', A.x, A.x + A.w, B.x, B.x + B.w],
    ];
    for (const [hit, orient, c, sideA, sideB, a0, a1, b0, b1] of tests) {
      if (hit && overlap1(a0, a1, b0, b1) > EPS) return { orient, c, sideA, sideB, lo: Math.max(a0, b0), hi: Math.min(a1, b1) };
    }
    return null;
  }

  function exteriorSides(r) {
    return ['N', 'S', 'W', 'E'].filter(side => r.segs[side].some(g => g.ext));
  }

  // ── Openings ──
  // Each opening: { kind: 'door'|'cased'|'entry'|'window', orient, faces:[f0,f1], a, b,
  //   rooms: [{ id, side }], swing?: { room, side, hinge: 'a'|'b', width } }
  function buildOpenings(rooms, F, fixtures = [], levels = null) {
    const stairs = fixtures.find(fx => fx.type === 'stairs');
    const openings = [];
    const hall = rooms.find(r => r.type === 'hall');
    const span = (id, side) => rooms[id].faces[side].span;

    const interiorOpening = (i, j, kind, a, b, extra = {}) => {
      const w = sharedWall(rooms[i], rooms[j]);
      openings.push({ kind, orient: w.orient, faces: [w.c - INT / 2, w.c + INT / 2], a, b,
        rooms: [{ id: i, side: w.sideA }, { id: j, side: w.sideB }], ...extra });
    };
    const commonSpan = (i, j) => {
      const w = sharedWall(rooms[i], rooms[j]);
      const si = span(i, w.sideA), sj = span(j, w.sideB);
      return [Math.max(si[0], sj[0], w.lo), Math.min(si[1], sj[1], w.hi)];
    };

    // Doors from the hall into each bedroom, bath and laundry, near the corner away
    // from the exterior so that corner stays free for furniture.
    rooms.forEach((r, i) => {
      if (r.zone !== 'private' && r.zone !== 'service') return;
      const w = sharedWall(r, hall);
      if (!w) return;
      const [s0, s1] = commonSpan(i, hall.id);
      const width = Math.min(DOOR_WIDTH[r.type], s1 - s0 - 2 * JAMB);
      if (width < 2) return;
      const extLow = near(w.orient === 'h' ? r.x : r.y, w.orient === 'h' ? F.x : F.y);
      const atStart = !extLow;
      const a = atStart ? s0 + JAMB : s1 - JAMB - width;
      interiorOpening(i, hall.id, 'door', a, a + width,
        { swing: { room: i, side: w.sideA, hinge: atStart ? 'a' : 'b', width } });
    });

    // Lower wing (half a level down): the stair core opens into the room at the foot of
    // the down flight; each other lower room gets a door from its neighbour in the stack.
    const changeX = levels && levels.changeX;
    const stair = rooms.find(r => r.type === 'stair');
    if (changeX != null && stair && stairs) {
      const lower = rooms.filter(r => r.x >= changeX - EPS);
      const first = lower.find(r => sharedWall(r, stair) &&
        Math.min(r.y + r.h, stair.y + stair.h) - Math.max(r.y, stairs.down.y0) >= 3);
      if (first) {
        const w = sharedWall(first, stair);
        const [s0, s1] = commonSpan(first.id, stair.id);
        const width = Math.min(2.67, s1 - s0 - 2 * JAMB);
        const a = s1 - JAMB - width; // near the foot of the flight
        interiorOpening(first.id, stair.id, 'door', a, a + width, { swing: { room: first.id, side: w.sideA, hinge: 'b', width } });
        const done = new Set([first.id]);
        let grew = true;
        while (grew) {
          grew = false;
          for (const r of lower) {
            if (done.has(r.id)) continue;
            const from = lower.find(q => done.has(q.id) && sharedWall(r, q) && sharedWall(r, q).orient === 'h');
            if (!from) continue;
            const ww = sharedWall(r, from);
            const [p0, p1] = commonSpan(r.id, from.id);
            const dw = Math.min(DOOR_WIDTH[r.type] || 2.67, p1 - p0 - 2 * JAMB);
            if (dw >= 2) interiorOpening(r.id, from.id, 'door', p0 + JAMB, p0 + JAMB + dw, { swing: { room: r.id, side: ww.sideA, hinge: 'a', width: dw } });
            done.add(r.id); grew = true;
          }
        }
      }
    }

    // The stair opens off the hall (or a living space) at its top end.
    rooms.forEach((r, i) => {
      if (r.type !== 'stair') return;
      const via = [hall, ...rooms.filter(q => q.zone === 'public')].find(q => sharedWall(r, q));
      if (!via) return;
      const [s0, s1] = commonSpan(i, via.id);
      if (s1 - s0 > 1.5) interiorOpening(i, via.id, 'cased', s0, s1);
    });

    // The hall opens fully into the public zone.
    rooms.forEach((r, i) => {
      if (r.zone !== 'public' || !sharedWall(hall, r)) return;
      const [s0, s1] = commonSpan(hall.id, i);
      if (s1 - s0 > 2) interiorOpening(hall.id, i, 'cased', s0, s1);
    });

    // Cased openings between living spaces: wide when the kitchen is open plan.
    rooms.forEach((r, i) => rooms.forEach((q, j) => {
      if (j <= i || r.zone !== 'public' || q.zone !== 'public' || !sharedWall(r, q)) return;
      const [s0, s1] = commonSpan(i, j);
      const len = s1 - s0;
      const open = r.type === 'kitchen-living' || q.type === 'kitchen-living';
      const width = open ? len - 1.5 : Math.min(5, len - 1.5);
      if (width < 3) return;
      const mid = (s0 + s1) / 2;
      interiorOpening(i, j, 'cased', mid - width / 2, mid + width / 2);
    }));

    // Fireplace: a masonry chimney in the north wall. It is recorded as an opening so
    // the wall lines break around it and windows, doors and furniture keep clear.
    for (const fx of fixtures) {
      if (fx.type !== 'fireplace') continue;
      const room = rooms.find(r => near(r.y, F.y) && r.faces.N.span[0] <= fx.x0 + EPS && r.faces.N.span[1] >= fx.x1 - EPS);
      if (!room) continue;
      openings.push({ kind: 'fireplace', orient: 'h', faces: [F.y, F.y + EXT], a: fx.x0, b: fx.x1,
        rooms: [{ id: room.id, side: 'N' }], exterior: 'N', fireplace: { ...fx, room: room.id } });
    }

    // Front door on a street side: Parker St (south), then California St (west).
    // Living spaces first; the door sits near the inner end of the wall so the
    // rest of the wall stays free for furniture.
    // Front door: only on a street side (the footprint edge), not facing the stair corner.
    const streetRange = (r, side) => {
      const edge = { N: F.y, S: F.y + F.h, W: F.x, E: F.x + F.w }[side];
      const c = { N: r.y, S: r.y + r.h, W: r.x, E: r.x + r.w }[side];
      if (!near(c, edge)) return null;
      const [s0, s1] = r.faces[side].span;
      return s1 - s0 >= 5 ? [s0, s1] : null;
    };
    const pub = rooms.filter(r => r.zone === 'public');
    const isLiving = r => r.type === 'living' || r.type === 'kitchen-living';
    let entryRoom, entrySide;
    for (const [test, side] of [[isLiving, 'S'], [isLiving, 'W'], [() => true, 'S'], [() => true, 'W'], [() => true, 'N'], [() => true, 'E']]) {
      entryRoom = pub.find(r => test(r) && streetRange(r, side));
      if (entryRoom) { entrySide = side; break; }
    }
    {
      const [s0, s1] = streetRange(entryRoom, entrySide);
      const width = 3;
      const center = entrySide === 'S' || entrySide === 'N' ? F.x + F.w / 2 : F.y + F.h / 2;
      const nearEnd = Math.abs(s1 - center) < Math.abs(s0 - center);
      const a = nearEnd ? s1 - 1 - width : s0 + 1;
      openings.push({ kind: 'entry', orient: entrySide === 'S' || entrySide === 'N' ? 'h' : 'v', faces: extFaces(entryRoom, entrySide),
        a, b: a + width, rooms: [{ id: entryRoom.id, side: entrySide }], exterior: entrySide,
        swing: { room: entryRoom.id, side: entrySide, hinge: nearEnd ? 'b' : 'a', width } });
    }

    // Any room still unreachable from the front door gets an opening from a reachable
    // neighbour: the hall first, then living spaces, then any room (the stairs only for
    // the lower wing). Existing and edited plans don't always follow the hall rule.
    const entry = openings.find(o => o.kind === 'entry');
    const reachable = () => {
      const seen = new Set(entry ? [entry.rooms[0].id] : []);
      let grew = true;
      while (grew) {
        grew = false;
        for (const o of openings) {
          if (o.rooms.length !== 2) continue;
          const [a, b] = o.rooms.map(x => x.id);
          if (seen.has(a) !== seen.has(b)) { seen.add(a); seen.add(b); grew = true; }
        }
      }
      return seen;
    };
    const rank = (r, q) => (q.type === 'hall' ? 0 : q.zone === 'public' ? 1 : q.type === 'stair' ? (r.lower ? 1.5 : 9) : 2);
    for (let guard = 0; guard < rooms.length; guard++) {
      const seen = reachable();
      const r = rooms.find(q => !seen.has(q.id));
      if (!r) break;
      const nbrs = rooms.filter(q => seen.has(q.id) && sharedWall(r, q) && rank(r, q) < 9).sort((p, q) => rank(r, p) - rank(r, q));
      let added = false;
      for (const q of nbrs) {
        const w = sharedWall(r, q);
        const [s0, s1] = commonSpan(r.id, q.id);
        if (r.zone === 'public' && q.zone === 'public') {
          const width = Math.min(5, s1 - s0 - 1.5);
          if (width < 3) continue;
          const mid = (s0 + s1) / 2;
          interiorOpening(r.id, q.id, 'cased', mid - width / 2, mid + width / 2);
        } else {
          const width = Math.min(DOOR_WIDTH[r.type] || 2.67, s1 - s0 - 2 * JAMB);
          if (width < 2) continue;
          interiorOpening(r.id, q.id, 'door', s0 + JAMB, s0 + JAMB + width, { swing: { room: r.id, side: w.sideA, hinge: 'a', width } });
        }
        added = true;
        break;
      }
      if (!added) break; // nothing fits: leave it (validation reports it)
    }

    // Windows centered on each exterior wall, clear of the front door.
    rooms.forEach((r, i) => {
      const want = WINDOW_WIDTH[r.type];
      if (!want) return;
      for (const side of exteriorSides(r)) {
        let free = extRanges(r, side).map(([p, q]) => [p + 0.75, q - 0.75]).filter(([p, q]) => q - p > 0);
        for (const o of openings) {
          if (o.exterior === side && o.rooms[0].id === i) {
            free = free.flatMap(([p, q]) => [[p, Math.min(q, o.a - 0.75)], [Math.max(p, o.b + 0.75), q]]).filter(([p, q]) => q - p > 0);
          }
        }
        const [p, q] = free.sort((m, k) => (k[1] - k[0]) - (m[1] - m[0]))[0] || [0, 0];
        const width = Math.min(want, q - p);
        if (width < 1.5) continue;
        const mid = (p + q) / 2;
        openings.push({ kind: 'window', orient: side === 'N' || side === 'S' ? 'h' : 'v', faces: extFaces(r, side),
          a: mid - width / 2, b: mid + width / 2, rooms: [{ id: i, side }], exterior: side });
      }
    });

    return openings;
  }

  // ── Furniture ──
  // Room context for placement: walls, blocked stretches, keep-out zones, placed items.
  function roomContext(room, openings) {
    const ctx = { room, faces: room.faces, blocks: { N: [], S: [], W: [], E: [] }, windows: { N: [], S: [], W: [], E: [] }, keepouts: [], items: [] };
    for (const o of openings) {
      for (const { id, side } of o.rooms) {
        if (id !== room.id) continue;
        if (o.kind === 'window') { ctx.windows[side].push([o.a, o.b]); continue; }
        ctx.blocks[side].push([o.a - 0.25, o.b + 0.25]);
        const face = room.faces[side];
        // Door swing, or a walkway in front of an opening.
        const swing = o.swing && o.swing.room === room.id;
        const hearth = o.kind === 'fireplace';
        const rect = uvRect(face, o.a, o.b, 0, swing ? o.swing.width : hearth ? 3 : 2.5);
        rect.kind = swing || hearth ? 'swing' : 'path';
        ctx.keepouts.push(rect);
      }
    }
    return ctx;
  }

  function fits(ctx, body, clear, { ignorePaths = false } = {}) {
    const I = ctx.room.interior;
    if (body.x0 < I.x0 - EPS || body.x1 > I.x1 + EPS || body.y0 < I.y0 - EPS || body.y1 > I.y1 + EPS) return false;
    if (clear && (clear.x0 < I.x0 - EPS || clear.x1 > I.x1 + EPS || clear.y0 < I.y0 - EPS || clear.y1 > I.y1 + EPS)) return false;
    for (const k of ctx.keepouts) if (!(ignorePaths && k.kind === 'path') && rectsOverlap(body, k)) return false;
    for (const it of ctx.items) {
      if (rectsOverlap(body, it.body) || (it.clear && rectsOverlap(body, it.clear))) return false;
      if (clear && rectsOverlap(clear, it.body)) return false;
    }
    return true;
  }

  // Place an item with its back against a wall. spec: { kind, w, d, clear, prefer: 'center'|'corner',
  // tall, sideScore(side) }. Returns the placed item or null.
  function placeOnWall(ctx, spec) {
    let best = null;
    for (const side of ['N', 'S', 'W', 'E']) {
      const face = ctx.faces[side];
      if (spec.d + (spec.clear || 0) > face.depth + EPS) continue;
      const [s0, s1] = face.span;
      const mid = (s0 + s1) / 2;
      for (let u = s0; u <= s1 - spec.w + EPS; u += STEP) {
        const u0 = Math.min(u, s1 - spec.w), u1 = u0 + spec.w;
        if (ctx.blocks[side].some(([a, b]) => overlap1(u0, u1, a, b) > EPS)) continue;
        if (spec.tall && ctx.windows[side].some(([a, b]) => overlap1(u0, u1, a, b) > EPS)) continue;
        const body = uvRect(face, u0, u1, 0, spec.d);
        const clear = spec.clear ? uvRect(face, u0, u1, spec.d, spec.d + spec.clear) : null;
        if (!fits(ctx, body, clear)) continue;
        let score = spec.prefer === 'corner' ? Math.min(u0 - s0, s1 - u1) : Math.abs((u0 + u1) / 2 - mid);
        if (spec.sideScore) score += spec.sideScore(side, face);
        if (!best || score < best.score - EPS) best = { score, side, u0, u1, body, clear };
      }
    }
    if (!best) return null;
    const item = { kind: spec.kind, side: best.side, u: best.u0, w: spec.w, d: spec.d, body: best.body, clear: best.clear, opts: spec.opts || {} };
    ctx.items.push(item);
    return item;
  }

  // Place an item at an exact spot on a wall (used for nightstands beside a bed).
  function placeAt(ctx, kind, side, u0, w, d) {
    const face = ctx.faces[side];
    if (u0 < face.span[0] - EPS || u0 + w > face.span[1] + EPS) return null;
    if (ctx.blocks[side].some(([a, b]) => overlap1(u0, u0 + w, a, b) > EPS)) return null;
    const body = uvRect(face, u0, u0 + w, 0, d);
    if (!fits(ctx, body, null)) return null;
    const item = { kind, side, u: u0, w, d, body, clear: null, opts: {} };
    ctx.items.push(item);
    return item;
  }

  // Dining table with chairs, as close to the room center as it fits.
  function placeTable(ctx) {
    const I = ctx.room.interior;
    const iw = I.x1 - I.x0, ih = I.y1 - I.y0;
    const along = iw >= ih ? 'x' : 'y';
    const options = [
      { kind: 'table-rect', zw: along === 'x' ? 8 : 6, zh: along === 'x' ? 6 : 8, size: 'large' },
      { kind: 'table-round', zw: 6.5, zh: 6.5, size: 'large' },
      { kind: 'table-round', zw: 5.5, zh: 5.5, size: 'small' },
    ];
    const cx = (I.x0 + I.x1) / 2, cy = (I.y0 + I.y1) / 2;
    for (const o of options) {
      let best = null;
      for (let x = I.x0; x <= I.x1 - o.zw + EPS; x += STEP) {
        for (let y = I.y0; y <= I.y1 - o.zh + EPS; y += STEP) {
          const body = { x0: x, y0: y, x1: x + o.zw, y1: y + o.zh };
          if (!fits(ctx, body, null, { ignorePaths: true })) continue;
          const score = Math.hypot(x + o.zw / 2 - cx, y + o.zh / 2 - cy);
          if (!best || score < best.score) best = { score, body };
        }
      }
      if (best) {
        const item = { kind: o.kind, body: best.body, clear: null, opts: { along, size: o.size } };
        ctx.items.push(item);
        return item;
      }
    }
    return null;
  }

  function doorSides(ctx) {
    return Object.keys(ctx.blocks).filter(s => ctx.blocks[s].length);
  }
  const opposite = { N: 'S', S: 'N', W: 'E', E: 'W' };

  function furnish(room, openings) {
    const ctx = roomContext(room, openings);
    const doors = doorSides(ctx);
    // Beds: headboard on the wall facing the door, never on the door wall.
    const bedSide = side => (doors.includes(side) ? 6 : 0) - (doors.some(d => opposite[d] === side) ? 3 : 0);

    const bed = (w, d, stands) => {
      const b = placeOnWall(ctx, { kind: 'bed', w, d, clear: 2, prefer: 'center', sideScore: bedSide });
      if (!b) return;
      for (const u of stands) placeAt(ctx, 'nightstand', b.side, u === 'left' ? b.u - 1.75 : b.u + b.w + 0.25, 1.5, 1.5);
    };
    const fireSide = openings.some(o => o.kind === 'fireplace' && o.rooms[0].id === room.id) ? 'N' : null;
    const sofaSide = s => (doors.includes(s) ? 2 : 0) + (fireSide && s === opposite[fireSide] ? -4 : 0);
    const sofa = () =>
      placeOnWall(ctx, { kind: 'sofa', w: 7, d: 3, clear: 4.5, prefer: 'center', sideScore: sofaSide }) ||
      placeOnWall(ctx, { kind: 'sofa', w: 6, d: 3, clear: 4.5, prefer: 'center', sideScore: sofaSide });
    const counter = () => {
      for (const w of [12, 10.5, 9, 8.5]) {
        const c = placeOnWall(ctx, { kind: 'counter', w, d: 2.5, clear: 3, prefer: 'corner', tall: false });
        if (c) return c;
      }
      // No wall has a full run free: split it, fridge + range on one wall, sink on another.
      const a = placeOnWall(ctx, { kind: 'counter-range', w: 5.25, d: 2.5, clear: 3, prefer: 'corner' });
      const b = placeOnWall(ctx, { kind: 'counter-sink', w: 4.5, d: 2, clear: 3, prefer: 'corner' });
      return a || b;
    };

    switch (room.type) {
      case 'primary': bed(5, 6.67, ['left', 'right']); break;
      case 'bedroom': bed(4.5, 6.25, ['right', 'left']); break;
      case 'living': case 'family': sofa(); break;
      case 'den': placeOnWall(ctx, { kind: 'sofa', w: 6, d: 3, clear: 3, prefer: 'center' }); break;
      case 'half-bath':
        placeOnWall(ctx, { kind: 'toilet', w: 1.75, d: 2.4, clear: 1.5, prefer: 'corner' });
        placeOnWall(ctx, { kind: 'vanity', w: 1.75, d: 1.4, clear: 1.25, prefer: 'corner' });
        break;
      case 'kitchen-living': counter(); sofa(); break;
      case 'kitchen': counter(); if (room.area >= 200) placeTable(ctx); break;
      case 'dining': placeTable(ctx); break;
      case 'bath': {
        // Tub across the narrow end when it fits wall to wall.
        const I = room.interior;
        const short = Math.min(I.x1 - I.x0, I.y1 - I.y0);
        const tubW = short <= 5.75 ? short : 5;
        placeOnWall(ctx, { kind: 'tub', w: tubW, d: 2.5, clear: 0, prefer: 'corner',
          sideScore: (s, f) => (Math.abs(f.span[1] - f.span[0] - tubW) < 0.8 ? 0 : 2) });
        placeOnWall(ctx, { kind: 'toilet', w: 1.75, d: 2.4, clear: 1.75, prefer: 'corner' });
        placeOnWall(ctx, { kind: 'vanity', w: 2.5, d: 1.75, clear: 2, prefer: 'corner' }) ||
          placeOnWall(ctx, { kind: 'vanity', w: 2, d: 1.5, clear: 1.75, prefer: 'corner' }) ||
          placeOnWall(ctx, { kind: 'vanity', w: 1.75, d: 1.4, clear: 1.25, prefer: 'corner' });
        break;
      }
      case 'laundry':
        placeOnWall(ctx, { kind: 'washer-dryer', w: 4.5, d: 2.25, clear: 2.5, prefer: 'corner', tall: true }) ||
          placeOnWall(ctx, { kind: 'washer-dryer-stack', w: 2.5, d: 2.5, clear: 2, prefer: 'corner', tall: true });
        break;
    }
    return ctx.items;
  }

  // Room label spot: center, else the first nearby point clear of furniture.
  function labelFor(room) {
    const I = room.interior;
    const size = Math.min(1.05, (I.x1 - I.x0 - 0.6) / (room.name.length * 0.52));
    const area = `${Math.round(room.area)} SF`;
    const bw = Math.max(room.name.length * size * 0.52, area.length * size * 0.42), bh = size * 2.2;
    const cands = [];
    for (const fy of [0.5, 0.3, 0.7, 0.15, 0.85]) for (const fx of [0.5, 0.3, 0.7, 0.2, 0.8]) cands.push([fx, fy]);
    for (const [fx, fy] of cands) {
      const x = I.x0 + (I.x1 - I.x0) * fx, y = I.y0 + (I.y1 - I.y0) * fy;
      const box = { x0: x - bw / 2, x1: x + bw / 2, y0: y - bh / 2, y1: y + bh / 2 };
      if (box.x0 < I.x0 || box.x1 > I.x1 || box.y0 < I.y0 || box.y1 > I.y1) continue;
      if (!room.furniture.some(it => rectsOverlap(box, it.body) || (it.clear && rectsOverlap(box, it.clear)))) return { x, y, size, area };
    }
    return { x: (I.x0 + I.x1) / 2, y: (I.y0 + I.y1) / 2, size, area };
  }

  function draftLayout(layout) {
    const F = layout.footprint;
    const outside = layout.rooms.filter(r => r.type === 'outside');
    const rooms = layout.rooms.filter(r => r.type !== 'outside').map((r, id) => {
      const room = { ...r, id };
      room.segs = { N: 0, S: 0, W: 0, E: 0 };
      for (const side of Object.keys(room.segs)) room.segs[side] = sideSegments(room, side, outside, F);
      room.interior = interiorOf(room);
      room.faces = facesOf(room.interior);
      return room;
    });
    const hall = rooms.find(r => r.type === 'hall');
    hall.id = rooms.indexOf(hall);
    if (layout.levels && layout.levels.changeX != null) rooms.forEach(r => { r.lower = r.x >= layout.levels.changeX - EPS; });
    const openings = buildOpenings(rooms, F, layout.fixtures || [], layout.levels || null);
    const bare = r => r.type === 'hall' || r.type === 'stair';
    rooms.forEach(r => { r.furniture = bare(r) ? [] : furnish(r, openings); });
    rooms.forEach(r => { r.label = bare(r) ? null : labelFor(r); });
    const changeX = layout.levels && layout.levels.changeX;
    if (changeX != null) rooms.forEach(r => { r.lower = r.x >= changeX - EPS; if (r.label && r.lower) r.label.area += ' · ½ LEVEL DN'; });
    return { seed: layout.seed, footprint: F, rooms, outside, openings,
      stairs: (layout.fixtures || []).find(fx => fx.type === 'stairs') || null };
  }

  // ── Rendering ──
  const line = (x1, y1, x2, y2) => `M${n3(x1)} ${n3(y1)}L${n3(x2)} ${n3(y2)}`;

  // Segments of [s0, s1] left after removing gaps.
  function minusGaps(s0, s1, gaps) {
    let segs = [[s0, s1]];
    for (const [a, b] of gaps) segs = segs.flatMap(([p, q]) => [[p, Math.min(q, a)], [Math.max(p, b), q]]).filter(([p, q]) => q - p > EPS);
    return segs;
  }
  const pt = (orient, u, n) => (orient === 'h' ? [u, n] : [n, u]);

  function wallPaths(draft) {
    const F = draft.footprint;
    const d = [];
    const sideLine = (orient, c, s0, s1, gaps) => {
      for (const [p, q] of minusGaps(s0, s1, gaps)) {
        const [x1, y1] = pt(orient, p, c), [x2, y2] = pt(orient, q, c);
        d.push(line(x1, y1, x2, y2));
      }
    };
    const ORIENT = { N: 'h', S: 'h', W: 'v', E: 'v' };
    const SIGN = { N: 1, S: -1, W: 1, E: -1 };          // into the room
    // Which neighbouring sides set where this side's face starts and ends.
    const CORNERS = { N: [['W', 0], ['E', 0]], S: [['W', 1], ['E', 1]], W: [['N', 0], ['S', 0]], E: [['N', 1], ['S', 1]] };
    const inset = g => (g.ext ? EXT : INT / 2);
    for (const r of draft.rooms) {
      const gaps = side => draft.openings.filter(o => o.rooms.some(x => x.id === r.id && x.side === side)).map(o => [o.a, o.b]);
      const extGaps = side => draft.openings.filter(o => o.exterior === side && o.rooms[0].id === r.id).map(o => [o.a, o.b]);
      for (const side of ['N', 'S', 'W', 'E']) {
        const segs = r.segs[side], orient = ORIENT[side], sign = SIGN[side];
        const c = { N: r.y, S: r.y + r.h, W: r.x, E: r.x + r.w }[side];
        const [a0, a1] = orient === 'h' ? [r.x, r.x + r.w] : [r.y, r.y + r.h];
        const end = ([nb, last]) => { const g = r.segs[nb]; return inset(last ? g[g.length - 1] : g[0]); };
        const start = a0 + end(CORNERS[side][0]), stop = a1 - end(CORNERS[side][1]);
        segs.forEach((g, i) => {
          // Inner face of this stretch.
          sideLine(orient, c + sign * inset(g), Math.max(g.a, start), Math.min(g.b, stop), gaps(side));
          // Outer face where the wall is exterior.
          if (g.ext) sideLine(orient, c, g.a, g.b, extGaps(side));
          // Where exterior meets interior along a side, close the thicker wall's end.
          const next = segs[i + 1];
          if (next && next.ext !== g.ext) {
            const [x1, y1] = pt(orient, g.b, c), [x2, y2] = pt(orient, g.b, c + sign * EXT);
            d.push(line(x1, y1, x2, y2));
          }
        });
      }
    }
    // Jambs close the wall at each side of every opening.
    for (const o of draft.openings) {
      if (o.kind === 'fireplace') continue;
      for (const u of [o.a, o.b]) {
        const [x1, y1] = pt(o.orient, u, o.faces[0]), [x2, y2] = pt(o.orient, u, o.faces[1]);
        d.push(line(x1, y1, x2, y2));
      }
    }
    return d.join('');
  }

  function openingPaths(draft) {
    const doors = [], swings = [], glass = [];
    for (const o of draft.openings) {
      if (o.kind === 'window') {
        const mid = (o.faces[0] + o.faces[1]) / 2;
        for (const off of [-0.07, 0.07]) {
          const [x1, y1] = pt(o.orient, o.a, mid + off), [x2, y2] = pt(o.orient, o.b, mid + off);
          glass.push(line(x1, y1, x2, y2));
        }
        continue;
      }
      if (!o.swing) continue;
      const room = draft.rooms[o.swing.room];
      const face = room.faces[o.swing.side];
      const hinge = o.swing.hinge === 'a' ? o.a : o.b, other = o.swing.hinge === 'a' ? o.b : o.a;
      const r = o.swing.width;
      const H = pt(o.orient, hinge, face.face);
      const T = pt(o.orient, hinge, face.face + face.dir * r);
      const P = pt(o.orient, other, face.face);
      doors.push(line(H[0], H[1], T[0], T[1]));
      const cross = (P[0] - H[0]) * (T[1] - H[1]) - (P[1] - H[1]) * (T[0] - H[0]);
      swings.push(`M${n3(P[0])} ${n3(P[1])}A${n3(r)} ${n3(r)} 0 0 ${cross > 0 ? 1 : 0} ${n3(T[0])} ${n3(T[1])}`);
    }
    return { doors: doors.join(''), swings: swings.join(''), glass: glass.join('') };
  }

  // Furniture symbols, drawn in a local frame: x along the wall (0..w), y away from it (0..d).
  const R = (x, y, w, h, extra = '') => `<rect x="${n3(x)}" y="${n3(y)}" width="${n3(w)}" height="${n3(h)}"${extra}/>`;
  const C = (cx, cy, r) => `<circle cx="${n3(cx)}" cy="${n3(cy)}" r="${n3(r)}"/>`;
  const E = (cx, cy, rx, ry) => `<ellipse cx="${n3(cx)}" cy="${n3(cy)}" rx="${n3(rx)}" ry="${n3(ry)}"/>`;
  const L = (x1, y1, x2, y2) => `<path d="${line(x1, y1, x2, y2)}"/>`;

  // "REF." on the fridge; turned back upright when the item is drawn on a south wall.
  const refLabel = (d, side) => {
    const y = n3(d / 2 + 0.25);
    const flip = side === 'S' ? ` transform="rotate(180 1.25 ${n3(d / 2)})"` : '';
    return `<text x="1.25" y="${y}" font-size="0.65" text-anchor="middle" class="draft-text"${flip}>REF.</text>`;
  };

  const SYMBOLS = {
    bed(w, d) {
      const pw = (w - 0.75) / 2;
      return R(0, 0, w, d) + R(0.25, 0.3, pw, 1.15) + R(0.5 + pw, 0.3, pw, 1.15) + L(0, 2.0, w, 2.0) + L(w * 0.6, 2.0, w, 2.8);
    },
    nightstand: (w, d) => R(0, 0, w, d) + C(w / 2, d / 2, 0.35),
    sofa(w, d) {
      const inner = w - 1.2;
      return R(0, 0, w, d, ' rx="0.25"') + R(0.6, 0.8, inner, d - 0.8) +
        L(0.6 + inner / 3, 0.8, 0.6 + inner / 3, d) + L(0.6 + 2 * inner / 3, 0.8, 0.6 + 2 * inner / 3, d) +
        E(w / 2, d + 2.5, Math.min(2, w / 3), 1);
    },
    counter(w, d, side) {
      const sinkX = w - 3.25;
      const rangeX = 2.5 + (sinkX - 2.5 - 2.5) / 2;
      return R(0, 0, w, 2) + R(0, 0, 2.5, d) +
        refLabel(d, side) +
        R(rangeX, 0.15, 2.5, 1.7) + C(rangeX + 0.65, 0.6, 0.3) + C(rangeX + 1.85, 0.6, 0.3) + C(rangeX + 0.65, 1.4, 0.3) + C(rangeX + 1.85, 1.4, 0.3) +
        R(sinkX, 0.3, 3, 1.4) + R(sinkX + 0.15, 0.4, 1.25, 1.2, ' rx="0.15"') + R(sinkX + 1.6, 0.4, 1.25, 1.2, ' rx="0.15"');
    },
    'counter-range': (w, d, side) => R(0, 0, w, 2) + R(0, 0, 2.5, d) +
      refLabel(d, side) +
      R(2.65, 0.15, 2.5, 1.7) + C(3.3, 0.6, 0.3) + C(4.5, 0.6, 0.3) + C(3.3, 1.4, 0.3) + C(4.5, 1.4, 0.3),
    'counter-sink': (w, d) => R(0, 0, w, d) + R(w / 2 - 1.5, 0.3, 3, 1.4) + R(w / 2 - 1.35, 0.4, 1.25, 1.2, ' rx="0.15"') + R(w / 2 + 0.1, 0.4, 1.25, 1.2, ' rx="0.15"'),
    tub: (w, d) => R(0, 0, w, d) + R(0.25, 0.25, w - 0.5, d - 0.5, ' rx="0.6"') + C(0.65, d / 2, 0.12),
    toilet: (w, d) => R(0.2, 0, w - 0.4, 0.65) + E(w / 2, 1.55, 0.6, 0.8),
    vanity: (w, d) => R(0, 0, w, d) + E(w / 2, d / 2 + 0.05, 0.75, 0.5),
    'washer-dryer-stack': (w, d) => R(0, 0, w, d) + C(w / 2, d / 2, 0.9) + L(0, 0, w, d) + L(w, 0, 0, d),
    'washer-dryer': (w, d) => R(0, 0, w / 2, d) + R(w / 2, 0, w / 2, d) + C(w / 4, d / 2, 0.8) + C(3 * w / 4, d / 2, 0.8),
  };

  function itemTransform(room, it) {
    const f = room.faces[it.side];
    switch (it.side) {
      case 'N': return `translate(${n3(it.u)} ${n3(f.face)})`;
      case 'S': return `translate(${n3(it.u + it.w)} ${n3(f.face)}) rotate(180)`;
      case 'W': return `translate(${n3(f.face)} ${n3(it.u + it.w)}) rotate(-90)`;
      case 'E': return `translate(${n3(f.face)} ${n3(it.u)}) rotate(90)`;
    }
  }

  function tableSvg(it) {
    const b = it.body;
    const cx = (b.x0 + b.x1) / 2, cy = (b.y0 + b.y1) / 2;
    const chair = (x, y) => R(x - 0.7, y - 0.7, 1.4, 1.4, ' rx="0.2"');
    if (it.kind === 'table-round') {
      const r = it.opts.size === 'small' ? 1.5 : 1.75, c = r + 0.65;
      return C(cx, cy, r) + chair(cx, cy - c) + chair(cx, cy + c) + chair(cx - c, cy) + chair(cx + c, cy);
    }
    const alongX = it.opts.along === 'x';
    const tw = alongX ? 5 : 3, th = alongX ? 3 : 5;
    let s = R(cx - tw / 2, cy - th / 2, tw, th);
    if (alongX) {
      for (const dx of [-1.2, 1.2]) s += chair(cx + dx, cy - 2.25) + chair(cx + dx, cy + 2.25);
      s += chair(cx - 3.25, cy) + chair(cx + 3.25, cy);
    } else {
      for (const dy of [-1.2, 1.2]) s += chair(cx - 2.25, cy + dy) + chair(cx + 2.25, cy + dy);
      s += chair(cx, cy - 3.25) + chair(cx, cy + 3.25);
    }
    return s;
  }

  // Fireplace in plan: chimney mass (projecting outside the wall) hatched as masonry,
  // a tapered firebox opening into the room, and a raised hearth in front.
  function fireplaceSvg(draft) {
    const o = draft.openings.find(op => op.kind === 'fireplace');
    if (!o) return '';
    const fx = o.fireplace;
    const out = draft.footprint.y - fx.depth, inner = o.faces[1];
    const cx = (fx.x0 + fx.x1) / 2;
    const open = Math.min(3, fx.x1 - fx.x0 - 1.2), back = open * 0.6;
    const backY = out + 0.45;
    const mass = `M${n3(fx.x0)} ${n3(out)}H${n3(fx.x1)}V${n3(inner)}H${n3(cx + open / 2)}L${n3(cx + back / 2)} ${n3(backY)}` +
      `H${n3(cx - back / 2)}L${n3(cx - open / 2)} ${n3(inner)}H${n3(fx.x0)}Z`;
    const hearth = { x: fx.x0, y: inner, w: fx.x1 - fx.x0, h: 1.67 };
    return `<g class="draft-fireplace">` +
      `<defs><pattern id="fp-hatch" width="0.3" height="0.3" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">` +
      `<path d="M0 0V0.3" stroke="${INK}" stroke-width="${W.light}"/></pattern></defs>` +
      `<path d="${mass}" fill="url(#fp-hatch)" stroke="${INK}" stroke-width="${W.wall}"/>` +
      `<rect x="${n3(hearth.x)}" y="${n3(hearth.y)}" width="${n3(hearth.w)}" height="${n3(hearth.h)}" fill="none" stroke="${INK}" stroke-width="${W.fine}"/>` +
      `</g>`;
  }

  // Stairs in plan: treads at 11" with an arrow and UP / DN for each flight. The up
  // flight runs east to the second-floor landing; the down flight runs south to the
  // lower wing. Flights are clipped to the stair room's interior.
  function stairSvg(draft) {
    const st = draft.stairs, room = draft.rooms.find(q => q.type === 'stair');
    if (!st || !room) return '';
    const I = room.interior, TREAD = 11 / 12;
    const clip = f => ({ x0: Math.max(f.x0, I.x0), x1: Math.min(f.x1, I.x1), y0: Math.max(f.y0, I.y0), y1: Math.min(f.y1, I.y1) });
    const up = clip(st.up), dn = clip(st.down);
    let over = '';
    if (st.up.x1 > I.x1 + 0.3) {
      // The part of the up flight beyond the stair room passes overhead: dashed.
      const x0 = I.x1 + 0.4;
      over += `M${n3(x0)} ${n3(up.y0)}H${n3(st.up.x1)}M${n3(x0)} ${n3(up.y1)}H${n3(st.up.x1)}`;
      for (let x = up.x1 + 0.6; x < st.up.x1; x += TREAD) over += line(x, up.y0, x, up.y1);
    }
    let d = '';
    // Up flight: risers across the band, run west to east; outline the flight.
    d += `M${n3(up.x0)} ${n3(up.y0)}H${n3(up.x1)}M${n3(up.x0)} ${n3(up.y1)}H${n3(up.x1)}`;
    for (let x = up.x0 + 0.6; x < up.x1 - 0.1; x += TREAD) d += line(x, up.y0, x, up.y1);
    const uy = (up.y0 + up.y1) / 2;
    d += line(up.x0 + 0.3, uy, up.x1 - 0.3, uy) + line(up.x1 - 0.85, uy - 0.35, up.x1 - 0.3, uy) + line(up.x1 - 0.85, uy + 0.35, up.x1 - 0.3, uy);
    // Down flight: treads across, run north to south.
    d += `M${n3(dn.x0)} ${n3(dn.y0)}V${n3(dn.y1)}M${n3(dn.x1)} ${n3(dn.y0)}V${n3(dn.y1)}`;
    for (let y = dn.y0 + 0.4; y < dn.y1 - 0.1; y += TREAD) d += line(dn.x0, y, dn.x1, y);
    const dx = (dn.x0 + dn.x1) / 2;
    d += line(dx, dn.y0 + 0.3, dx, dn.y1 - 0.3) + line(dx - 0.35, dn.y1 - 0.85, dx, dn.y1 - 0.3) + line(dx + 0.35, dn.y1 - 0.85, dx, dn.y1 - 0.3);
    const txt = (x, y, t, anchor = 'middle') => `<text class="draft-stair-up" x="${n3(x)}" y="${n3(y)}" font-size="0.75" font-style="italic" text-anchor="${anchor}" fill="#000" font-family="'Arial Narrow', Arial, sans-serif">${t}</text>`;
    return `<path class="draft-stair" fill="none" stroke="${INK}" stroke-width="${W.fine}" d="${d}"/>` +
      (over ? `<path class="draft-stair-over" fill="none" stroke="${INK}" stroke-width="${W.light}" stroke-dasharray="0.4 0.25" d="${over}"/>` : '') +
      txt(up.x0 + 0.35, uy - 0.45, 'UP', 'start') + txt(dx + 0.15, dn.y0 - 0.2 + 1.2, 'DN', 'start');
  }

  const feetIn = ft => { const i = Math.round(ft * 12); return i % 12 ? `${Math.floor(i / 12)}'-${i % 12}"` : `${i / 12}'`; };

  // The floor above, drawn the usual way for "above": dashed outlines and labels.
  // upper: { footprint, rooms: [{ name, x, y, w, h, type }], doors: [{ x0, x1, y, into, hinge }] }
  function renderUpper(upper) {
    if (!upper) return '';
    const dash = 'stroke-dasharray="0.6 0.35"';
    let d = '';
    for (const r of upper.rooms) d += `M${n3(r.x)} ${n3(r.y)}h${n3(r.w)}v${n3(r.h)}h${n3(-r.w)}Z`;
    // Door swings: a leaf and a quarter arc, swinging into the room on the `into` side.
    let doors = '';
    for (const dr of upper.doors || []) {
      const w = dr.x1 - dr.x0, dir = dr.into === 'N' ? -1 : 1;
      const hx = dr.hinge === 'a' ? dr.x0 : dr.x1, ox = dr.hinge === 'a' ? dr.x1 : dr.x0;
      const tipY = dr.y + dir * w;
      const sweep = ((ox - hx) * (tipY - dr.y) - 0) > 0 ? 1 : 0;
      doors += `M${n3(hx)} ${n3(dr.y)}V${n3(tipY)}M${n3(ox)} ${n3(dr.y)}A${n3(w)} ${n3(w)} 0 0 ${sweep} ${n3(hx)} ${n3(tipY)}`;
    }
    const F = upper.footprint;
    const out = [`<g class="upper-floor">`,
      `<path d="M${n3(F.x)} ${n3(F.y)}h${n3(F.w)}v${n3(F.h)}h${n3(-F.w)}Z" fill="none" stroke="#2f5d8a" stroke-width="0.12" ${dash}/>`,
      `<path d="${d}" fill="none" stroke="#2f5d8a" stroke-width="0.05" ${dash}/>`,
      doors ? `<path class="upper-doors" d="${doors}" fill="none" stroke="#2f5d8a" stroke-width="0.035" ${dash}/>` : ''];
    for (const r of upper.rooms.filter(q => q.type === 'closet')) {
      out.push(`<text x="${n3(r.x + r.w / 2)}" y="${n3(r.y + r.h / 2 + 0.25)}" font-size="0.6" font-style="italic" text-anchor="middle" fill="#2f5d8a" font-family="'Arial Narrow', Arial, sans-serif">CL.</text>`);
    }
    for (const r of upper.rooms.filter(q => q.type === 'bedroom')) {
      out.push(`<text x="${n3(r.x + r.w / 2)}" y="${n3(r.y + r.h / 2 - 0.2)}" font-size="0.85" font-style="italic" text-anchor="middle" fill="#2f5d8a" font-family="'Arial Narrow', Arial, sans-serif">${r.name.toUpperCase().replace(/[&<>"]/g, '')}</text>` +
        `<text x="${n3(r.x + r.w / 2)}" y="${n3(r.y + r.h / 2 + 0.8)}" font-size="0.65" font-style="italic" text-anchor="middle" fill="#2f5d8a" font-family="'Arial Narrow', Arial, sans-serif">≈${feetIn(r.w)} × ${feetIn(r.h)}${upper.approximate ? ' (APPROX.)' : ''}</text>`);
    }
    out.push(`<text x="${n3(F.x + F.w - 0.4)}" y="${n3(F.y + F.h - 0.4)}" font-size="0.7" font-style="italic" text-anchor="end" fill="#2f5d8a" font-family="'Arial Narrow', Arial, sans-serif">SECOND FLOOR ABOVE</text>`);
    out.push('</g>');
    return out.join('');
  }

  // highlight: [{ name, n }] — rooms changed by an option, tagged with the change number.
  function highlightSvg(draft, highlight) {
    const ACC = '#c2502b';
    const out = [];
    for (const h of highlight) {
      const r = draft.rooms.find(q => q.name === h.name);
      if (!r) continue;
      const I = r.interior;
      out.push(`<rect x="${n3(I.x0 + 0.3)}" y="${n3(I.y0 + 0.3)}" width="${n3(I.x1 - I.x0 - 0.6)}" height="${n3(I.y1 - I.y0 - 0.6)}" fill="none" stroke="${ACC}" stroke-width="0.12" stroke-dasharray="0.5 0.3"/>`);
      out.push(`<circle cx="${n3(I.x0 + 1.1)}" cy="${n3(I.y0 + 1.1)}" r="0.7" fill="${ACC}"/>` +
        `<text x="${n3(I.x0 + 1.1)}" y="${n3(I.y0 + 1.42)}" font-size="0.9" font-weight="700" text-anchor="middle" fill="#ffffff" font-family="Arial, sans-serif">${Number(h.n) || ''}</text>`);
    }
    return out.length ? `<g class="draft-highlight">${out.join('')}</g>` : '';
  }

  function renderDraft(draft, { labels = true, areas = true, highlight = [] } = {}) {
    const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
    const o = openingPaths(draft);
    const F = draft.footprint;
    const parts = [`<g class="draft" data-seed="${draft.seed}">`];
    // White sheet over the footprint, so whatever is drawn underneath (the existing
    // plan and its notes) doesn't show through. The page hides it when comparing.
    parts.push(`<path class="draft-mask" fill="#ffffff" stroke="none" d="${draft.rooms.map(r => `M${n3(r.x)} ${n3(r.y)}h${n3(r.w)}v${n3(r.h)}h${n3(-r.w)}Z`).join('')}"/>`);
    parts.push(`<path class="draft-wall" fill="none" stroke="${INK}" stroke-width="${W.wall}" d="${wallPaths(draft)}"/>`);
    parts.push(fireplaceSvg(draft));
    parts.push(stairSvg(draft));
    parts.push(`<path class="draft-window" fill="none" stroke="${INK}" stroke-width="${W.fine}" d="${o.glass}"/>`);
    parts.push(`<path class="draft-door" fill="none" stroke="${INK}" stroke-width="${W.door}" d="${o.doors}"/>`);
    parts.push(`<path class="draft-swing" fill="none" stroke="${INK}" stroke-width="${W.light}" d="${o.swings}"/>`);
    parts.push(`<g class="draft-furniture" fill="none" stroke="${INK}" stroke-width="${W.fine}">`);
    for (const r of draft.rooms) {
      for (const it of r.furniture) {
        if (it.kind.startsWith('table')) { parts.push(tableSvg(it)); continue; }
        parts.push(`<g transform="${itemTransform(r, it)}">${SYMBOLS[it.kind](it.w, it.d, it.side)}</g>`);
      }
    }
    parts.push('</g>');
    parts.push(highlightSvg(draft, highlight));
    if (labels) {
      parts.push(`<g class="draft-labels" fill="#000" font-family="'Arial Narrow', Arial, sans-serif" font-style="italic" text-anchor="middle">`);
      for (const r of draft.rooms) {
        if (!r.label) continue;
        const { x, y, size, area } = r.label;
        parts.push(`<text x="${n3(x)}" y="${n3(areas ? y - size * 0.1 : y + size * 0.35)}" font-size="${n3(size)}">${esc(r.name.toUpperCase())}</text>`);
        if (areas) parts.push(`<text x="${n3(x)}" y="${n3(y + size * 0.95)}" font-size="${n3(size * 0.75)}">${area}</text>`);
      }
      parts.push('</g>');
    }
    parts.push('</g>');
    return parts.join('');
  }

  return { EXT, INT, draftLayout, renderDraft, renderUpper, rectsOverlap };
});
