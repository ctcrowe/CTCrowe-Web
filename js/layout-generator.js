// Rule-based layout generator for the 1603 Parker St footprint.
// From a seed it picks a program (bedrooms, open or separate kitchen, which end
// the living spaces go), then splits the footprint into rooms:
//   public zone (living, kitchen, dining) | private zone (bedrooms, bath, laundry
//   on either side of a hall that opens into the public zone).
// Every room must meet a minimum width and area; the generator retries until it does.
// Units are feet, origin at the house NW corner (x east, y south), matching the drawing.
// These are concept layouts for testing, not designed or code-checked plans.
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.LayoutGenerator = api;
})(typeof self !== 'undefined' ? self : this, function () {
  // The house: 47' x 25' overall, minus the exterior-stair corner at the southwest
  // (measured from the permit drawing: the west wall stops at 13', the stair corner
  // is 7'-6" wide). The footprint and outside dimensions are LOCKED: layouts keep
  // this outline, and validateLayout rejects changes unless allowFootprintChange.
  const FOOTPRINT = { x: 0, y: 0, w: 47, h: 25 };
  const NOTCH = { type: 'outside', name: 'Exterior stair', x: 0, y: 13, w: 7.5, h: 12 };
  // The interior stair up to the second floor, measured from the permit drawing: 2'-10"
  // treads between walls at x 32' and 35.5', rising north from the south wall to about
  // y = 14'. Fixed in every layout so the upstairs stays reachable. Its room runs from
  // the hall to the south wall (at least 11' long; extra length is landing).
  const STAIR = { type: 'stair', name: 'Stair', x: 32, w: 3.5, minLength: 11 };
  // The second floor, from the owner's note: two bedrooms of about 10' x 11' over the
  // northeast, reached by the stair. Positions are approximate until marked up.
  const UPPER = {
    approximate: true,
    footprint: { x: 27, y: 0, w: 20, h: 14.5 },
    rooms: [
      { type: 'bedroom', name: 'Bedroom (up)', x: 27, y: 0, w: 10, h: 11 },
      { type: 'bedroom', name: 'Bedroom (up)', x: 37, y: 0, w: 10, h: 11 },
      { type: 'hall', name: 'Landing', x: 27, y: 11, w: 20, h: 3.5 },
    ],
    stairTop: { x: 32, y: 14.5, w: 3.5 },
  };
  const UPPER_BEDROOMS = UPPER.rooms.filter(r => r.type === 'bedroom').length;
  // The existing fireplace: a chimney on the north wall, measured from the permit
  // drawing (x 4.5' to 9.5', projecting 1'-1 1/2" outside). Every layout keeps it,
  // and the room in front of it must be a living space that spans the whole hearth.
  const FIREPLACE = { type: 'fireplace', side: 'N', x0: 4.5, x1: 9.5, depth: 1.13 };
  const HEARTH_MARGIN = 0.5; // room must extend this far past each side of the chimney
  const FIREPLACE_ROOMS = ['living', 'kitchen-living'];
  const HALL_DEPTH = 3.5;
  const GRID = 0.5; // walls land on 6" increments

  // Minimum short side (ft) and area (sf) per room type, and the zone each belongs to.
  const RULES = {
    'kitchen-living': { minSide: 12, minArea: 260, zone: 'public' },
    living:   { minSide: 11, minArea: 150, zone: 'public' },
    kitchen:  { minSide: 8,  minArea: 90,  zone: 'public' },
    dining:   { minSide: 9,  minArea: 90,  zone: 'public' },
    primary:  { minSide: 10.5, minArea: 130, zone: 'private' },
    bedroom:  { minSide: 9,  minArea: 90,  zone: 'private' },
    bath:     { minSide: 5,  minArea: 38,  zone: 'service' },
    laundry:  { minSide: 5,  minArea: 25,  zone: 'service' },
    hall:     { minSide: 3,  minArea: 0,   zone: 'circulation' },
    outside:  { minSide: 0,  minArea: 0,   zone: 'outside' },     // the stair corner: not part of the house
    stair:    { minSide: 3,  minArea: 0,   zone: 'circulation' }, // the fixed interior stair
  };

  function rng(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  const snap = v => Math.round(v / GRID) * GRID;
  const sumArea = rooms => rooms.reduce((s, r) => s + r.target, 0);
  const between = (rand, lo, hi) => lo + rand() * (hi - lo);

  function shuffle(list, rand) {
    const a = [...list];
    for (let i = a.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      [a[i], a[j]] = [a[j], a[i]];
    }
    return a;
  }

  // Choose the program for a seed.
  // `fixed` pins any of bedrooms / baths / openPlan / publicSide. Random numbers are
  // drawn the same way either way, so a seed's other choices don't shift.
  function pickProgram(rand, fixed = {}) {
    const [r1, r2, r3, r4] = [rand(), rand(), rand(), rand()];
    const bedrooms = fixed.bedrooms ?? (r1 < 0.5 ? 2 : 3);
    const openPlan = fixed.openPlan ?? (r2 < 0.5);
    const baths = fixed.baths ?? (bedrooms === 3 && r3 < 0.5 ? 2 : 1);
    const publicSide = fixed.publicSide ?? (r4 < 0.5 ? 'west' : 'east');

    const pub = openPlan
      ? [{ type: 'kitchen-living', name: 'Kitchen / Living', target: 340 }, { type: 'dining', name: 'Dining', target: 120 }]
      : [{ type: 'living', name: 'Living', target: 220 }, { type: 'kitchen', name: 'Kitchen', target: 140 }, { type: 'dining', name: 'Dining', target: 110 }];

    const north = [{ type: 'primary', name: 'Primary bedroom', target: 165 }];
    const south = [];
    for (let i = 2; i <= bedrooms; i++) {
      const room = { type: 'bedroom', name: `Bedroom ${i}`, target: 120 };
      (i === 2 ? south : north).push(room);
    }
    for (let i = 1; i <= baths; i++) (i === 1 ? south : north).push({ type: 'bath', name: baths > 1 ? `Bath ${i}` : 'Bath', target: 50 });
    south.push({ type: 'laundry', name: 'Laundry', target: 35 });

    return { bedrooms, baths, openPlan, publicSide, pub, north, south };
  }

  const ceilG = v => Math.ceil(v / GRID - 1e-9) * GRID;
  const floorG = v => Math.floor(v / GRID + 1e-9) * GRID;
  // Narrowest a group of rooms can be squeezed in either direction.
  const need = group => Math.max(...group.map(r => RULES[r.type].minSide));

  // Split `rect` among `rooms` by binary slicing, with cuts on a 6" grid.
  // Every split point and both cut directions are scored: cuts must leave each side
  // wide enough for its rooms, then stay close to the target areas and avoid long,
  // skinny rooms. A little randomness picks among near-equal options.
  // `directions`: which cuts are allowed. [true] = only north-south walls, so every
  // room spans the full depth of `rect` (used beside the hall so each room touches it).
  function splitRooms(rect, rooms, rand, out, directions = [true, false]) {
    if (rooms.length === 1) {
      out.push({ ...rooms[0], x: rect.x, y: rect.y, w: rect.w, h: rect.h });
      return;
    }
    const total = sumArea(rooms);
    let best = null;
    for (let k = 1; k < rooms.length; k++) {
      const a = rooms.slice(0, k), b = rooms.slice(k);
      const frac = sumArea(a) / total;
      for (const acrossX of directions) {
        const len = acrossX ? rect.w : rect.h;     // length being divided
        const depth = acrossX ? rect.h : rect.w;   // shared by both sides
        if (depth < need(a) || depth < need(b)) continue;
        const lo = ceilG(need(a)), hi = floorG(len - need(b));
        if (lo > hi) continue;
        const cut = Math.min(Math.max(snap(len * frac), lo), hi);
        let score = Math.abs(cut / len - frac) * 2 + rand() * 0.25;
        for (const [group, size] of [[a, cut], [b, len - cut]]) {
          if (group.length === 1) score += Math.max(0, Math.max(size / depth, depth / size) - 2) * 0.6;
        }
        if (!best || score < best.score) best = { score, a, b, cut, acrossX };
      }
    }
    if (!best) {
      // Nothing fits; split the longer side by area and let the caller retry.
      const k = Math.ceil(rooms.length / 2);
      const a = rooms.slice(0, k);
      const acrossX = directions.length === 1 ? directions[0] : rect.w >= rect.h;
      const len = acrossX ? rect.w : rect.h;
      best = { a, b: rooms.slice(k), acrossX, cut: Math.min(Math.max(snap(len * sumArea(a) / total), GRID), len - GRID) };
    }
    const { a, b, cut, acrossX } = best;
    if (acrossX) {
      splitRooms({ x: rect.x, y: rect.y, w: cut, h: rect.h }, a, rand, out, directions);
      splitRooms({ x: rect.x + cut, y: rect.y, w: rect.w - cut, h: rect.h }, b, rand, out, directions);
    } else {
      splitRooms({ x: rect.x, y: rect.y, w: rect.w, h: cut }, a, rand, out, directions);
      splitRooms({ x: rect.x, y: rect.y + cut, w: rect.w, h: rect.h - cut }, b, rand, out, directions);
    }
  }

  function violations(rooms) {
    const out = [];
    for (const r of rooms) {
      const rule = RULES[r.type];
      const side = Math.min(r.w, r.h), area = r.w * r.h;
      if (side < rule.minSide) out.push(`${r.name} is ${side}' wide (min ${rule.minSide}')`);
      if (area < rule.minArea) out.push(`${r.name} is ${Math.round(area)} sf (min ${rule.minArea} sf)`);
    }
    return out;
  }

  // The hall must meet a single public room for at least 3', so there is room for
  // an opening between them (a hall ending at a room corner would be a dead end).
  function hallProblems(rooms) {
    const hall = rooms.find(r => r.type === 'hall');
    const ok = rooms.some(r => {
      if (r.zone !== 'public') return false;
      const touches = Math.abs(r.x + r.w - hall.x) < 1e-9 || Math.abs(hall.x + hall.w - r.x) < 1e-9;
      const overlap = Math.min(r.y + r.h, hall.y + hall.h) - Math.max(r.y, hall.y);
      return touches && overlap >= 3 - 1e-9;
    });
    return ok ? [] : ['Hall does not line up with a living space'];
  }

  // The room the fireplace opens into (on the north wall, spanning the hearth).
  function fireplaceRoom(rooms, F = FOOTPRINT) {
    return rooms.find(r => Math.abs(r.y - F.y) < 1e-9 &&
      r.x <= FIREPLACE.x0 - HEARTH_MARGIN + 1e-9 && r.x + r.w >= FIREPLACE.x1 + HEARTH_MARGIN - 1e-9) || null;
  }

  // Fireplace and requested-room checks. `require`: [{ types, x, y, label }] means the
  // room containing (x, y) must be one of `types`.
  function requirementProblems(rooms, { fireplaceTypes = FIREPLACE_ROOMS, require = [] } = {}) {
    const out = [];
    const fp = fireplaceRoom(rooms);
    if (!fp) out.push('A wall splits the fireplace hearth');
    else if (!fireplaceTypes.includes(fp.type)) out.push(`The fireplace opens into ${fp.name}, not a living space`);
    for (const req of require) {
      const r = rooms.find(q => req.x >= q.x && req.x <= q.x + q.w && req.y >= q.y && req.y <= q.y + q.h);
      if (!r || !req.types.includes(r.type)) out.push(req.label || `Requested ${req.types[0]} at (${req.x}, ${req.y}) not met`);
    }
    return out;
  }

  function attempt(program, rand) {
    const F = FOOTPRINT;
    const pubArea = sumArea(program.pub);
    const privArea = sumArea(program.north) + sumArea(program.south) + HALL_DEPTH * 22;
    const pubW = Math.min(STAIR.x - 5, Math.max(NOTCH.w + 9.5, program.minPubW || 0, snap(F.w * (pubArea / (pubArea + privArea)) * between(rand, 0.9, 1.1))));
    const privW = F.w - pubW;
    const pubX = program.publicSide === 'west' ? F.x : F.x + privW;
    const privX = program.publicSide === 'west' ? F.x + pubW : F.x;

    const rooms = [];
    // The stair corner sits at the west end, inside the living-space zone. Rectangles
    // can only fill the L around it with a cut along its north edge: a full-width
    // strip above it (where the fireplace is) and a block east of it.
    const north = { x: pubX, y: F.y, w: pubW, h: NOTCH.y - F.y };
    const south = { x: pubX + NOTCH.w, y: NOTCH.y, w: pubW - NOTCH.w, h: F.y + F.h - NOTCH.y };
    const pub = shuffle(program.pub, rand);
    const share = (north.w * north.h) / (north.w * north.h + south.w * south.h);
    const total = sumArea(pub);
    let k = 1, best = Infinity, acc = 0;
    for (let i = 1; i < pub.length; i++) {
      acc += pub[i - 1].target;
      const score = Math.abs(acc / total - share) + rand() * 0.15;
      if (score < best) { best = score; k = i; }
    }
    splitRooms(north, pub.slice(0, k), rand, rooms);
    splitRooms(south, pub.slice(k), rand, rooms);
    rooms.push({ ...NOTCH, target: 0 });

    // Private zone: a band of rooms along the north, the hall, then the fixed stair
    // running from the hall to the south wall with rooms either side of it. The hall
    // must end where the stair can still be 11' long, and every room touches the hall.
    const hallBottomMax = F.y + F.h - STAIR.minLength;
    const northH = snap(between(rand, 9, hallBottomMax - HALL_DEPTH - F.y));
    const hallBottom = F.y + northH + HALL_DEPTH;
    rooms.push({ type: 'hall', name: 'Hall', target: 0, x: privX, y: F.y + northH, w: privW, h: HALL_DEPTH });
    rooms.push({ ...STAIR, target: 0, y: hallBottom, h: F.y + F.h - hallBottom });
    const southH = F.y + F.h - hallBottom;
    const regions = [
      { x: privX, y: F.y, w: privW, h: northH },
      { x: privX, y: hallBottom, w: STAIR.x - privX, h: southH },
      { x: STAIR.x + STAIR.w, y: hallBottom, w: F.x + F.w - STAIR.x - STAIR.w, h: southH },
    ].filter(g => g.w > 0.01);
    // Deal the bedrooms, baths and laundry into the three areas: each area gets at
    // least one room, rooms only go where they're deep enough, and the widths add up.
    const pool = shuffle([...program.north, ...program.south], rand);
    // Of several valid deals, keep the one whose rooms best fill each area at their
    // intended sizes (so a laundry doesn't end up alone in a bedroom-sized space).
    let groups = null, bestFit = Infinity;
    for (let t = 0; t < 40; t++) {
      const g = regions.map(() => []);
      let ok = true;
      for (const room of pool) {
        const fits = regions.map((r, i) => (RULES[room.type].minSide <= r.h + 1e-9 ? i : -1)).filter(i => i >= 0);
        if (!fits.length) { ok = false; break; }
        const total = fits.reduce((t2, i) => t2 + regions[i].w, 0);
        let pick = rand() * total, idx = fits[0];
        for (const i of fits) { pick -= regions[i].w; if (pick <= 0) { idx = i; break; } }
        g[idx].push(room);
      }
      if (!ok || !g.every((list, i) => list.length && list.reduce((w, r) => w + RULES[r.type].minSide, 0) <= regions[i].w + 1e-9)) continue;
      const fit = g.reduce((sum, list, i) => {
        const want = list.reduce((w, r) => w + r.target / regions[i].h, 0);
        return sum + Math.abs(want - regions[i].w) / regions[i].w;
      }, 0) + rand() * 0.1;
      if (fit < bestFit) { bestFit = fit; groups = g; }
    }
    if (!groups) groups = regions.map((_, i) => (i === 0 ? pool : []));
    regions.forEach((r, i) => { if (groups[i].length) splitRooms(r, groups[i], rand, rooms, [true]); });

    return rooms.map(({ target, ...r }) => ({ ...r, area: r.w * r.h, zone: RULES[r.type].zone }));
  }

  // Generate one layout. Deterministic for a given seed.
  // Generate one layout. Deterministic for a given seed and options.
  // opts.require: requested rooms at points (see requirementProblems);
  // opts.fireplaceTypes: room types allowed in front of the fireplace;
  // opts.program: fix parts of the program, e.g. { bedrooms: 2 }.
  // If a program keeps failing, a new one is drawn every 40 attempts.
  function generateLayout(seed, { maxAttempts = 400, require = [], fireplaceTypes = FIREPLACE_ROOMS, program: pinned = {} } = {}) {
    const rand = rng(seed);
    // The fireplace is at the west end, so the living spaces go there.
    const fixed = { ...pinned, publicSide: 'west' };
    // Requested living spaces must fall inside the living zone: widen it to reach them.
    const publicTypes = Object.keys(RULES).filter(t => RULES[t].zone === 'public');
    const reach = Math.max(0, ...require.filter(q => q.types.every(t => publicTypes.includes(t))).map(q => snap(q.x + 1.5)));
    const withReach = p => Object.assign(p, { minPubW: reach });
    let program = withReach(pickProgram(rand, fixed));
    let best = null;
    for (let i = 0; i < maxAttempts; i++) {
      if (i > 0 && i % 40 === 0) program = withReach(pickProgram(rand, fixed));
      const rooms = attempt(program, rand);
      const problems = [...violations(rooms), ...hallProblems(rooms), ...requirementProblems(rooms, { fireplaceTypes, require })];
      if (!best || problems.length < best.problems.length) best = { rooms, problems, attempts: i + 1, program };
      if (!problems.length) break;
    }
    const { bedrooms, baths, openPlan, publicSide } = best.program;
    return {
      seed,
      footprint: { ...FOOTPRINT },
      fixtures: [{ ...FIREPLACE }],
      program: { bedrooms, baths, openPlan, publicSide },
      rooms: best.rooms,
      valid: best.problems.length === 0,
      problems: best.problems,
      attempts: best.attempts,
      summary: `${bedrooms} bed + ${UPPER_BEDROOMS} up · ${baths} bath · ${openPlan ? 'open kitchen' : 'separate kitchen'}`,
    };
  }

  // 10.5 -> 10'-6", 12 -> 12'
  function feetInches(ft) {
    let inches = Math.round(ft * 12);
    const f = Math.floor(inches / 12);
    inches -= f * 12;
    return inches ? `${f}'-${inches}"` : `${f}'`;
  }

  // Check any layout (generated, or a revision loaded from storage) before drawing it.
  // Returns { layout, errors, warnings }: errors mean it can't be drawn; warnings
  // are rule breaks (room sizes, hall access) worth showing but still drawable.
  // `layout` is a clean copy with zone and area filled in.
  function validateLayout(input, { allowFootprintChange = false, allowStairMove = false } = {}) {
    const errors = [], warnings = [];
    const num = v => typeof v === 'number' && Number.isFinite(v);
    if (!input || typeof input !== 'object' || !Array.isArray(input.rooms) || !input.rooms.length) {
      return { layout: null, errors: ['Layout has no rooms'], warnings };
    }
    const F = input.footprint || FOOTPRINT;
    if (![F.x, F.y, F.w, F.h].every(num) || F.w <= 0 || F.h <= 0) return { layout: null, errors: ['Footprint is not a valid rectangle'], warnings };
    const rooms = [];
    for (const r of input.rooms) {
      if (!r || !RULES[r.type] || typeof r.name !== 'string' || ![r.x, r.y, r.w, r.h].every(num) || r.w <= 0 || r.h <= 0) {
        errors.push(`Room ${rooms.length + 1} is missing a known type, a name, or a valid size`);
        continue;
      }
      rooms.push({ type: r.type, name: r.name.slice(0, 40), x: r.x, y: r.y, w: r.w, h: r.h, zone: RULES[r.type].zone, area: r.w * r.h });
    }
    if (errors.length) return { layout: null, errors, warnings };
    const E = 1e-6;
    if (!allowFootprintChange) {
      if ([F.x - FOOTPRINT.x, F.y - FOOTPRINT.y, F.w - FOOTPRINT.w, F.h - FOOTPRINT.h].some(d => Math.abs(d) > E)) {
        errors.push(`The footprint is locked at ${FOOTPRINT.w}' x ${FOOTPRINT.h}'`);
      }
      const notch = rooms.filter(r => r.type === 'outside');
      const exact = notch.length === 1 && ['x', 'y', 'w', 'h'].every(k => Math.abs(notch[0][k] - NOTCH[k]) < E);
      if (!exact) errors.push('The exterior stair corner (southwest, 7\'-6" x 12\') must stay outside the house');
      if (errors.length) return { layout: null, errors, warnings };
    }
    if (!allowStairMove) {
      const st = rooms.filter(r => r.type === 'stair');
      const exact = st.length === 1 && Math.abs(st[0].x - STAIR.x) < E && Math.abs(st[0].w - STAIR.w) < E &&
        Math.abs(st[0].y + st[0].h - (F.y + F.h)) < E && st[0].h >= STAIR.minLength - E;
      if (!exact) {
        errors.push(`The stair to the second floor must stay in place (x ${STAIR.x}' to ${STAIR.x + STAIR.w}', running from the south wall at least ${STAIR.minLength}')`);
        return { layout: null, errors, warnings };
      }
    }
    for (const r of rooms) {
      if (r.x < F.x - E || r.y < F.y - E || r.x + r.w > F.x + F.w + E || r.y + r.h > F.y + F.h + E) errors.push(`${r.name} extends outside the footprint`);
    }
    for (let i = 0; i < rooms.length; i++) for (let j = i + 1; j < rooms.length; j++) {
      const a = rooms[i], b = rooms[j];
      if (a.x < b.x + b.w - E && b.x < a.x + a.w - E && a.y < b.y + b.h - E && b.y < a.y + a.h - E) errors.push(`${a.name} overlaps ${b.name}`);
    }
    const area = rooms.reduce((t, r) => t + r.area, 0);
    if (Math.abs(area - F.w * F.h) > 0.01) errors.push(`Rooms cover ${Math.round(area)} sf of the ${Math.round(F.w * F.h)} sf footprint`);
    if (rooms.filter(r => r.type === 'hall').length !== 1) errors.push('Layout needs exactly one hall');
    if (!rooms.some(r => r.zone === 'public')) errors.push('Layout needs at least one living space');
    if (errors.length) return { layout: null, errors, warnings };

    // Any living space may take the fireplace in a revision (generated options default to the living room).
    warnings.push(...violations(rooms), ...hallProblems(rooms), ...requirementProblems(rooms, { fireplaceTypes: ['living', 'kitchen-living', 'dining'] }));
    const hall = rooms.find(r => r.type === 'hall');
    for (const r of rooms.filter(r => r.zone === 'private' || r.zone === 'service' || r.type === 'stair')) {
      const sharesEdge = (Math.abs(r.y + r.h - hall.y) < E || Math.abs(r.y - (hall.y + hall.h)) < E || Math.abs(r.x + r.w - hall.x) < E || Math.abs(r.x - (hall.x + hall.w)) < E) &&
        (Math.min(r.x + r.w, hall.x + hall.w) - Math.max(r.x, hall.x) > 2 || Math.min(r.y + r.h, hall.y + hall.h) - Math.max(r.y, hall.y) > 2);
      if (!sharesEdge) warnings.push(`${r.name} has no wall on the hall, so it gets no door`);
    }
    const program = input.program || {
      bedrooms: rooms.filter(r => r.type === 'primary' || r.type === 'bedroom').length,
      baths: rooms.filter(r => r.type === 'bath').length,
      openPlan: rooms.some(r => r.type === 'kitchen-living'),
    };
    return { layout: { seed: input.seed ?? null, footprint: { x: F.x, y: F.y, w: F.w, h: F.h }, fixtures: [{ ...FIREPLACE }], program, rooms }, errors, warnings };
  }

  const houseArea = rooms => rooms.filter(r => r.type !== 'outside').reduce((t, r) => t + r.w * r.h, 0);

  return { FOOTPRINT, NOTCH, STAIR, UPPER, FIREPLACE, RULES, generateLayout, validateLayout, fireplaceRoom, houseArea, feetInches, violations };
});
