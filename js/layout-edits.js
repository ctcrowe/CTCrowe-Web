// Options as small changes to the existing house, instead of full redesigns.
//
// EXISTING_ROOMS models today's 1603 Parker St as rectangles (simplified from the
// permit drawing: alcoves and closets folded into the rooms they open from). An
// option is that plan plus 1 to 3 edits, each a plain-language change:
//   - change a room's use            "Turn Bedroom 1 into a kitchen"
//   - swap two rooms' uses           "Swap Bedroom 1 and Kitchen"
//   - remove a wall between two rooms "Remove the wall between Kitchen and Dining"
//   - move a wall a foot or few      "Move the wall between Bath and Bedroom 1 2' west"
//   - carve a small room out of one  "Carve a 4' x 11' laundry out of the east end of Den"
// Every result is checked with validateLayout: no errors, and no more rule warnings
// than the existing house has. The footprint, fireplace, stairs, hall and the
// half-level change are never edited. Units are feet, origin at the NW corner.
(function (root, factory) {
  const node = typeof module === 'object' && module.exports;
  const G = node ? require('./layout-generator.js') : root.LayoutGenerator;
  const D = node ? require('./plan-drafter.js') : root.PlanDrafter;
  const api = factory(G, D);
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.LayoutEdits = api;
})(typeof self !== 'undefined' ? self : this, function (G, D) {
  const { RULES, validateLayout, LEVEL_X, FOOTPRINT, feetInches } = G;
  const E = 1e-6;
  const near = (a, b) => Math.abs(a - b) < E;

  // Today's house (owner-confirmed level line at 35.5'). Sums to the full 47' x 25'.
  const EXISTING_ROOMS = [
    { type: 'living', name: 'Living', x: 0, y: 0, w: 15, h: 13 },
    { type: 'primary', name: 'Bedroom 1', x: 15, y: 0, w: 13.5, h: 13 },
    { type: 'bath', name: 'Bath', x: 28.5, y: 0, w: 7, h: 11 },
    { type: 'hall', name: 'Hall', x: 28.5, y: 11, w: 3.5, h: 5 },
    { type: 'stair', name: 'Stairs', x: 32, y: 11, w: 3.5, h: 14 },
    { type: 'outside', name: 'Exterior stair', x: 0, y: 13, w: 7.5, h: 12 },
    { type: 'dining', name: 'Dining', x: 7.5, y: 13, w: 9.5, h: 12 },
    { type: 'kitchen', name: 'Kitchen', x: 17, y: 13, w: 11.5, h: 12 },
    { type: 'pantry', name: 'Pantry', x: 28.5, y: 16, w: 3.5, h: 9 },
    { type: 'closet', name: 'Closet', x: 35.5, y: 0, w: 5, h: 6 },
    { type: 'half-bath', name: 'Half bath', x: 35.5, y: 6, w: 5, h: 5 },
    { type: 'den', name: 'Den', x: 40.5, y: 0, w: 6.5, h: 11 },
    { type: 'family', name: 'Family room', x: 35.5, y: 11, w: 11.5, h: 14 },
  ];

  const LABEL = {
    living: 'Living', dining: 'Dining', kitchen: 'Kitchen', 'kitchen-living': 'Kitchen / Living',
    primary: 'Primary bedroom', bedroom: 'Bedroom', den: 'Den', family: 'Family room',
    bath: 'Bath', 'half-bath': 'Half bath', laundry: 'Laundry', closet: 'Closet', pantry: 'Pantry',
  };
  const NOUN = {
    living: 'a living room', dining: 'a dining room', kitchen: 'a kitchen', 'kitchen-living': 'an open kitchen / living room',
    primary: 'a primary bedroom', bedroom: 'a bedroom', den: 'a den', family: 'a family room',
    bath: 'a bath', 'half-bath': 'a half bath', laundry: 'a laundry', closet: 'a closet', pantry: 'a pantry',
  };
  const FIXED = new Set(['stair', 'outside', 'hall']);
  const MAIN_TYPES = ['living', 'dining', 'kitchen', 'kitchen-living', 'primary', 'bedroom', 'den', 'bath', 'half-bath', 'laundry', 'closet', 'pantry'];
  const LOWER_TYPES = ['family', 'den', 'bedroom', 'primary', 'bath', 'half-bath', 'laundry', 'closet'];
  const SMALL = new Set(['bath', 'half-bath', 'laundry', 'closet', 'pantry']);
  const SMALL_MAX = 60; // sf: rooms this size or smaller take small uses, larger ones don't

  const clone = rooms => rooms.map(({ type, name, x, y, w, h }) => ({ type, name, x, y, w, h }));
  const isLower = r => r.x >= LEVEL_X - E;
  const editable = r => !FIXED.has(r.type);
  const typesFor = r => (isLower(r) ? LOWER_TYPES : MAIN_TYPES);
  const fits = (type, w, h) => Math.min(w, h) >= RULES[type].minSide - E && w * h >= RULES[type].minArea - E;
  const sizeOk = (type, w, h) => fits(type, w, h) && SMALL.has(type) === (w * h <= SMALL_MAX + E);
  const ft = v => feetInches(v);

  function uniqueName(type, rooms, except = []) {
    const taken = new Set(rooms.filter(r => !except.includes(r)).map(r => r.name));
    const base = LABEL[type];
    if (!taken.has(base)) return base;
    for (let i = 2; i < 30; i++) if (!taken.has(`${base} ${i}`)) return `${base} ${i}`;
    return `${base} ${Date.now()}`;
  }

  // Two rooms that share one complete edge (together they form a rectangle).
  function fullEdge(a, b) {
    if (near(a.x + a.w, b.x) && near(a.y, b.y) && near(a.h, b.h)) return { axis: 'x', first: a, second: b };
    if (near(b.x + b.w, a.x) && near(a.y, b.y) && near(a.h, b.h)) return { axis: 'x', first: b, second: a };
    if (near(a.y + a.h, b.y) && near(a.x, b.x) && near(a.w, b.w)) return { axis: 'y', first: a, second: b };
    if (near(b.y + b.h, a.y) && near(a.x, b.x) && near(a.w, b.w)) return { axis: 'y', first: b, second: a };
    return null;
  }

  // ── Move builders. Each returns { kind, desc, apply(rooms) -> rooms, touched(rooms) -> names } ──
  // Rooms are found by name in the list passed to apply, so moves can be replayed.
  const byName = (rooms, n) => rooms.find(r => r.name === n);

  function changeUseMove(r, type, rooms) {
    const name = uniqueName(type, rooms, [r]);
    return {
      kind: 'use', desc: `Turn ${r.name} into ${NOUN[type]}`, key: `use:${r.name}:${type}`, src: [r.name],
      apply: rs => { const q = byName(rs, r.name); q.type = type; q.name = name; return rs; },
      names: [name],
    };
  }

  // Rearrange: several rooms change use together, e.g. a three-way move of kitchen,
  // dining and bedroom. assignments: [[room, newType], ...]
  function usesMove(assignments, rooms) {
    const parts = assignments.map(([r, t]) => `${r.name} into ${NOUN[t]}`);
    const desc = 'Turn ' + (parts.length > 2 ? parts.slice(0, -1).join(', ') + ', and ' + parts[parts.length - 1] : parts.join(' and '));
    const src = assignments.map(([r]) => r.name);
    const newNames = [];
    return {
      kind: 'rearrange', desc, key: 'uses:' + assignments.map(([r, t]) => r.name + '>' + t).sort().join('|'), src,
      apply: rs => {
        const targets = assignments.map(([r, t]) => [byName(rs, r.name), t]);
        targets.forEach(([q, t]) => { q.type = t; q.name = ''; });
        newNames.length = 0;
        targets.forEach(([q, t]) => { q.name = uniqueName(t, rs.filter(x => x.name)); newNames.push(q.name); });
        return rs;
      },
      get names() { return newNames.length ? [...newNames] : src; },
    };
  }

  function swapMove(a, b) {
    return {
      kind: 'swap', desc: `Swap ${a.name} and ${b.name}`, key: `swap:${[a.name, b.name].sort().join('|')}`, src: [a.name, b.name],
      apply: rs => {
        const p = byName(rs, a.name), q = byName(rs, b.name);
        [p.type, q.type] = [q.type, p.type];
        [p.name, q.name] = [q.name, p.name];
        return rs;
      },
      names: [a.name, b.name],
    };
  }

  function mergedType(a, b) {
    const ts = new Set([a.type, b.type]);
    if (ts.has('kitchen-living')) return 'kitchen-living';
    if (ts.has('kitchen') && (ts.has('living') || ts.has('dining'))) return 'kitchen-living';
    if (ts.has('living') && ts.has('dining')) return 'living';
    // A bath or laundry only absorbs a closet or pantry; it never disappears into a room.
    const keep = [a, b].find(r => ['bath', 'half-bath', 'laundry'].includes(r.type));
    if (keep) {
      const other = keep === a ? b : a;
      return other.type === 'closet' || other.type === 'pantry' ? keep.type : null;
    }
    return a.w * a.h >= b.w * b.h ? a.type : b.type;
  }

  function removeWallMove(a, b, edge, rooms) {
    let type = mergedType(a, b);
    if (!type) return null;
    const { first, second, axis } = edge;
    const w = axis === 'x' ? first.w + second.w : first.w, h = axis === 'y' ? first.h + second.h : first.h;
    // Too small for an open kitchen/living room: it stays a kitchen, with the dining space.
    if (type === 'kitchen-living' && !fits(type, w, h) && fits('kitchen', w, h)) type = 'kitchen';
    if (!fits(type, w, h)) return null;
    const keepName = [a, b].find(r => r.type === type);
    const name = keepName ? keepName.name : uniqueName(type, rooms, [a, b]);
    const opens = type === 'kitchen-living' && a.type !== 'kitchen-living' && b.type !== 'kitchen-living';
    return {
      kind: 'wall', desc: `Remove the wall between ${a.name} and ${b.name}${opens ? ' (open kitchen)' : ''}`, key: `merge:${[a.name, b.name].sort().join('|')}`, src: [a.name, b.name],
      apply: rs => {
        const p = byName(rs, first.name), q = byName(rs, second.name);
        const merged = { type, name, x: p.x, y: p.y, w: axis === 'x' ? p.w + q.w : p.w, h: axis === 'y' ? p.h + q.h : p.h };
        return rs.filter(r => r !== p && r !== q).concat([merged]);
      },
      names: [name],
    };
  }

  function moveWallMove(edge, d) {
    const { first, second, axis } = edge;
    const fw = axis === 'x' ? first.w + d : first.w, fh = axis === 'y' ? first.h + d : first.h;
    const sw = axis === 'x' ? second.w - d : second.w, sh = axis === 'y' ? second.h - d : second.h;
    if (!fits(first.type, fw, fh) || !fits(second.type, sw, sh)) return null;
    const dir = axis === 'x' ? (d > 0 ? 'east' : 'west') : (d > 0 ? 'south' : 'north');
    const grows = d > 0 ? first : second;
    const gw = grows === first ? (axis === 'x' ? fw : fh) : (axis === 'x' ? sw : sh);
    return {
      kind: 'move', desc: `Move the wall between ${first.name} and ${second.name} ${ft(Math.abs(d))} ${dir} (${grows.name} becomes ${ft(gw)} ${axis === 'x' ? 'wide' : 'deep'})`,
      key: `move:${first.name}|${second.name}:${d}`, src: [first.name, second.name],
      apply: rs => {
        const p = byName(rs, first.name), q = byName(rs, second.name);
        if (axis === 'x') { p.w += d; q.x += d; q.w -= d; } else { p.h += d; q.y += d; q.h -= d; }
        return rs;
      },
      names: [first.name, second.name],
    };
  }

  function carveMove(r, side, type, depth, rooms) {
    const horiz = side === 'N' || side === 'S';
    const sw = horiz ? r.w : depth, sh = horiz ? depth : r.h;
    const rw = horiz ? r.w : r.w - depth, rh = horiz ? r.h - depth : r.h;
    if (!sizeOk(type, sw, sh) || !fits(r.type, rw, rh)) return null;
    const name = uniqueName(type, rooms);
    const sideWord = { N: 'north', S: 'south', W: 'west', E: 'east' }[side];
    return {
      kind: 'carve', desc: `Carve ${NOUN[type]} (${ft(sw)} × ${ft(sh)}) out of the ${sideWord} end of ${r.name}`,
      key: `carve:${r.name}:${side}:${type}:${depth}`, src: [r.name],
      apply: rs => {
        const p = byName(rs, r.name);
        const strip = { type, name, x: p.x, y: p.y, w: sw, h: sh };
        if (side === 'S') strip.y = p.y + p.h - depth;
        if (side === 'E') strip.x = p.x + p.w - depth;
        if (side === 'N') p.y += depth;
        if (side === 'W') p.x += depth;
        if (horiz) p.h -= depth; else p.w -= depth;
        return rs.concat([strip]);
      },
      names: [r.name, name],
    };
  }

  // Every candidate edit on a plan, grouped by kind.
  function candidateMoves(rooms) {
    const out = { use: [], swap: [], wall: [], move: [], carve: [] };
    const ed = rooms.filter(editable);
    for (const r of ed) {
      for (const t of typesFor(r)) {
        const rename = ['primary', 'bedroom'].includes(t) && ['primary', 'bedroom'].includes(r.type);
        if (t !== r.type && !rename && sizeOk(t, r.w, r.h)) out.use.push(changeUseMove(r, t, rooms));
      }
      if (r.w * r.h >= 90) {
        for (const side of ['N', 'S', 'E', 'W']) {
          for (const t of ['bath', 'half-bath', 'laundry', 'closet', 'pantry']) {
            if (!typesFor(r).includes(t)) continue;
            for (const depth of [3, 4, 5, 6]) { const m = carveMove(r, side, t, depth, rooms); if (m) out.carve.push(m); }
          }
        }
      }
    }
    out.rearrange = [];
    const big = ed.filter(r => !isLower(r) && !SMALL.has(r.type));
    for (const a of big) for (const b of big) for (const c of big) {
      if (a === b || b === c || a === c || a.name > b.name || a.name > c.name) continue; // each cycle once
      if (new Set([a.type, b.type, c.type]).size < 3) continue;
      // a takes c's use, b takes a's, c takes b's.
      const asg = [[a, c.type], [b, a.type], [c, b.type]];
      if (asg.every(([r, t]) => sizeOk(t, r.w, r.h))) out.rearrange.push(usesMove(asg, rooms));
    }
    for (let i = 0; i < ed.length; i++) for (let j = i + 1; j < ed.length; j++) {
      const a = ed[i], b = ed[j];
      if (isLower(a) !== isLower(b)) continue; // never across the half-level change
      if (a.type !== b.type && typesFor(a).includes(b.type) && typesFor(b).includes(a.type) &&
        sizeOk(b.type, a.w, a.h) && sizeOk(a.type, b.w, b.h)) out.swap.push(swapMove(a, b));
      const edge = fullEdge(a, b);
      if (!edge) continue;
      const m = removeWallMove(a, b, edge, rooms);
      if (m) out.wall.push(m);
      for (const d of [-3, -2, -1, 1, 2, 3]) { const mv = moveWallMove(edge, d); if (mv) out.move.push(mv); }
    }
    return out;
  }

  // What the house must keep, whatever the edits: one kitchen, a full bath, a living
  // space, and at least one bedroom below the second floor.
  function programProblems(rooms) {
    const n = (...types) => rooms.filter(r => types.includes(r.type)).length;
    const out = [];
    if (n('kitchen', 'kitchen-living') !== 1) out.push('The house needs exactly one kitchen');
    if (n('bath') < 1) out.push('The house needs a full bath');
    if (n('living', 'kitchen-living', 'family') < 1) out.push('The house needs a living space');
    if (n('primary', 'bedroom') < 1) out.push('The ground floor needs a bedroom');
    return out;
  }

  // Every room reachable from the front door in the drafted plan.
  function walkable(layout) {
    if (!D) return true;
    const d = D.draftLayout(layout);
    const entry = d.openings.find(o => o.kind === 'entry');
    if (!entry) return false;
    const seen = new Set([entry.rooms[0].id]);
    let grew = true;
    while (grew) {
      grew = false;
      for (const o of d.openings) {
        if (o.rooms.length !== 2) continue;
        const [a, b] = o.rooms.map(x => x.id);
        if (seen.has(a) !== seen.has(b)) { seen.add(a); seen.add(b); grew = true; }
      }
    }
    return d.rooms.every(r => seen.has(r.id));
  }

  // Kinds of rule warnings. An edit may not add a kind the existing house doesn't have
  // (a bedroom at the fireplace, a hall cut off from the living spaces, an undersized room).
  const KINDS = [[/fireplace/, 'fireplace'], [/no wall on the hall/, 'hall-door'], [/walk through/, 'walk-through'],
    [/line up with a living/, 'hall-living'], [/can't be reached/, 'unreachable'], [/wide \(min|sf \(min/, 'size']];
  const kindsOf = warnings => new Set(warnings.map(w => (KINDS.find(([re]) => re.test(w)) || [null, 'other'])[1]));
  const BASE = () => {
    const w = validateLayout({ footprint: { ...FOOTPRINT }, rooms: clone(EXISTING_ROOMS) }).warnings;
    return { count: w.length, kinds: kindsOf(w) };
  };

  // Apply a move and check the result. Returns the validated layout or null.
  function tryMove(layout, mv, base, { program = true } = {}) {
    const rooms = mv.apply(clone(layout.rooms));
    const v = validateLayout({ footprint: layout.footprint, rooms });
    if (v.errors.length || v.warnings.length > base.count) return null;
    if ([...kindsOf(v.warnings)].some(k => !base.kinds.has(k))) return null;
    if ((program && programProblems(v.layout.rooms).length) || !walkable(v.layout)) return null;
    return v.layout;
  }

  function existingLayout() {
    return validateLayout({ footprint: { ...FOOTPRINT }, rooms: clone(EXISTING_ROOMS) }).layout;
  }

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
  const shuffle = (a, rand) => { a = [...a]; for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };

  // Where each change happened (room rectangles right after it), so tags follow the
  // place even when a later edit renames or merges the room.
  const rectsOf = (layout, names) => layout.rooms.filter(r => names.includes(r.name)).map(({ x, y, w, h }) => ({ x, y, w, h }));
  // Highlights: for each change, the final room covering each place it touched.
  function highlightsFor(layout, changes) {
    const out = [];
    for (const c of changes) {
      for (const p of c.rects || []) {
        const cx = p.x + p.w / 2, cy = p.y + p.h / 2;
        const r = layout.rooms.find(q => cx >= q.x && cx <= q.x + q.w && cy >= q.y && cy <= q.y + q.h);
        if (r && !out.some(h => h.name === r.name)) out.push({ name: r.name, n: c.n });
      }
    }
    return out;
  }

  // An option: the existing plan plus 1 to 3 checked edits. Deterministic per seed.
  function generateOption(seed) {
    const rand = rng(seed * 2654435761 + 17);
    const base = existingLayout();
    const baseRules = BASE();
    const count = 1 + Math.floor(rand() * 3);
    let layout = base;
    const changes = [], used = new Set(), touched = new Set();
    for (let step = 0; step < count; step++) {
      const groups = candidateMoves(layout.rooms);
      let done = false;
      for (const kind of shuffle(Object.keys(groups), rand)) {
        // Edits to real rooms first; shuffling closets and half baths comes last.
        const tiny = mv => mv.src.every(n => { const q = byName(layout.rooms, n); return q && q.w * q.h <= SMALL_MAX; });
        const ordered = shuffle(groups[kind], rand).sort((p, q) => tiny(p) - tiny(q));
        for (const mv of ordered.slice(0, 40)) {
          if (used.has(mv.key) || mv.src.some(n => touched.has(n))) continue;
          const next = tryMove(layout, mv, baseRules);
          if (!next) continue;
          layout = next;
          used.add(mv.key);
          changes.push({ n: step + 1, kind: mv.kind, desc: mv.desc, names: mv.names, rects: rectsOf(layout, mv.names) });
          mv.names.forEach(n => touched.add(n));
          done = true;
          break;
        }
        if (done) break;
      }
      if (!done) break;
    }
    layout.seed = seed;
    const summary = changes.map(c => c.desc).join('; ');
    return { seed, layout, changes, highlight: highlightsFor(layout, changes), summary };
  }

  // Replay named edits (used to build revisions from a markup): [{ op, ... }]
  //   { op: 'use', room, type } | { op: 'swap', a, b } | { op: 'wall', a, b }
  //   { op: 'move', a, b, d }  (a is west/north of b; d > 0 moves the wall east/south)
  //   { op: 'carve', room, side, type, depth }
  function applyEdits(edits, { from = existingLayout() } = {}) {
    let layout = from;
    const baseRules = BASE();
    const changes = [];
    edits.forEach((e, i) => {
      const rooms = layout.rooms;
      const r = n => { const q = byName(rooms, n); if (!q) throw new Error(`No room named ${n}`); return q; };
      let mv = null;
      if (e.op === 'use') mv = changeUseMove(r(e.room), e.type, rooms);
      if (e.op === 'swap') mv = swapMove(r(e.a), r(e.b));
      if (e.op === 'uses') mv = usesMove(Object.entries(e.set).map(([n, t]) => [r(n), t]), rooms);
      if (e.op === 'wall') { const edge = fullEdge(r(e.a), r(e.b)); mv = edge && removeWallMove(r(e.a), r(e.b), edge, rooms); }
      if (e.op === 'move') { const edge = fullEdge(r(e.a), r(e.b)); mv = edge && moveWallMove(edge, edge.first.name === e.a ? e.d : -e.d); }
      if (e.op === 'carve') mv = carveMove(r(e.room), e.side, e.type, e.depth, rooms);
      if (!mv) throw new Error(`Edit ${i + 1} (${e.op}) can't be applied`);
      const next = tryMove(layout, mv, baseRules, { program: false });
      if (!next) {
        const v = validateLayout({ footprint: layout.footprint, rooms: mv.apply(clone(layout.rooms)) });
        throw new Error(`Edit ${i + 1} (${mv.desc}) breaks a rule: ${[...v.errors, ...v.warnings].join('; ')}`);
      }
      layout = next;
      changes.push({ n: i + 1, kind: mv.kind, desc: mv.desc, names: mv.names, rects: rectsOf(layout, mv.names) });
    });
    const missing = programProblems(layout.rooms);
    if (missing.length) throw new Error(missing.join('; '));
    return { layout, changes, highlight: highlightsFor(layout, changes) };
  }

  return { EXISTING_ROOMS, existingLayout, candidateMoves, generateOption, applyEdits, fullEdge, programProblems, walkable };
});
