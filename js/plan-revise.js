// "Revise now": ask Claude (from the published page) to redraw a plan from a markup.
// Pure helpers live here so they can be tested in Node: the prompt, the room
// tagging for notes and strokes, the answer check, and revision ids.
//
// The page sends buildRevisePrompt(...) with a check_layout tool (validateLayout),
// so Claude can test and fix its plan before answering with JSON:
//   { rooms: [{ type, name, x, y, w, h }], summary, unmet }
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.PlanRevise = api;
})(typeof self !== 'undefined' ? self : this, function () {
  const roomAt = (rooms, x, y) => rooms.find(r => x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h) || null;
  const f1 = v => Math.round(v * 10) / 10;

  // Points of a stroke, either [[x, y], ...] or flat [x0, y0, x1, y1, ...].
  const strokePoints = s => (Array.isArray(s[0]) ? s : Array.from({ length: Math.floor(s.length / 2) }, (_, i) => [s[2 * i], s[2 * i + 1]]));

  // Rooms a stroke passes through, in order, without repeats.
  function roomsAlong(rooms, points) {
    const out = [];
    for (const [x, y] of points) {
      const r = roomAt(rooms, x, y);
      const name = r ? r.name : 'outside the house';
      if (out[out.length - 1] !== name) out.push(name);
    }
    return out;
  }

  function rulesText(RULES, FIREPLACE, footprint) {
    const lines = Object.entries(RULES).filter(([t]) => !['hall', 'outside', 'stair'].includes(t))
      .map(([t, r]) => `  - "${t}": short side at least ${r.minSide} ft, area at least ${r.minArea} sf`);
    return [
      `- Rooms are axis-aligned rectangles that exactly tile the footprint (x ${footprint.x} to ${footprint.x + footprint.w}, y ${footprint.y} to ${footprint.y + footprint.h}): no gaps, no overlaps, nothing outside. Use multiples of 0.5 ft for x, y, w, h.`,
      '- Allowed room types (use these exact strings), with minimum sizes:',
      ...lines,
      '  - "hall": exactly one, at least 3 ft wide.',
      '- On the main floor (west of x = 37.5), every room of type primary, bedroom, bath or laundry must share at least 3 ft of wall with the hall (that wall gets its door).',
      '- The hall must share at least 3 ft of wall with one room of type living, kitchen-living, kitchen or dining.',
      `- The fireplace is fixed on the north wall (y = 0) from x ${FIREPLACE.x0} to ${FIREPLACE.x1}. The room in front of it must be of type living, kitchen-living or dining, must touch y = 0, and must span at least x ${FIREPLACE.x0 - 0.5} to ${FIREPLACE.x1 + 0.5}.`,
      '- Room names must be unique (for example "Bedroom 2", "Bath 1").',
      '- The house is a split level. Rooms east of x = 37.5 are the lower wing, half a story down (under the second floor). No room may cross x = 37.5.',
      '- The room of type "stair" holds the flight up to the second floor and the flight down to the lower wing: keep it exactly as it is in the current plan. The hall must keep sharing its west wall.',
      '- Lower-wing rooms are reached from the foot of the stair down (the east wall of the stair room, from y 16 south) and then through each other, stacked north to south. You may walk through a family room, or through a bedroom only to reach its own bath; never through a bath or laundry.',
      '- The "family" type (family room, at least 8.5 ft wide) may only be used in the lower wing.',
      '- THE FOOTPRINT IS LOCKED. Do not change the outside dimensions. The room of type "outside" (the exterior stair corner) is not part of the house: keep it exactly as it is in the current plan. If the markup asks for something that would change the footprint, do not do it; explain in "unmet".',
    ].join('\n');
  }

  // The full prompt: instructions, the plan, the markup, the rules, the reply format.
  function buildRevisePrompt({ layout, planName, markup, RULES, FIREPLACE }) {
    const rooms = layout.rooms.map(r => ({ type: r.type, name: r.name, x: r.x, y: r.y, w: r.w, h: r.h }));
    const notes = (markup.notes || []).map((n, i) => {
      const r = roomAt(rooms, n.x, n.y);
      const text = String(n.text || '').trim() || '(no text; the pin marks a spot)';
      return `  ${i + 1}. Pin at (${f1(n.x)}, ${f1(n.y)}), ${r ? `in ${r.name}` : 'outside the house'}: "${text}"`;
    });
    const strokes = (markup.strokes || []).map((s, i) => {
      const pts = strokePoints(s);
      const shown = pts.length > 12 ? pts.filter((_, k) => k % Math.ceil(pts.length / 12) === 0 || k === pts.length - 1) : pts;
      return `  ${i + 1}. Polyline ${shown.map(([x, y]) => `(${f1(x)}, ${f1(y)})`).join(' ')}; passes through ${roomsAlong(rooms, pts).join(' -> ')}`;
    });
    const comment = String(markup.comment || '').trim();
    return [
      `You are revising a concept floor plan for a house at 1603 Parker St, as the owner (an architect) marked it up.`,
      `Units are feet. Origin (0, 0) is the house's northwest corner; x increases east, y increases south. Parker St runs along the south side (y = ${layout.footprint.y + layout.footprint.h}) and California St along the west side (x = ${layout.footprint.x}).`,
      '',
      `CURRENT PLAN: "${planName}". Rooms are rectangles {type, name, x, y, w, h}:`,
      JSON.stringify(rooms),
      '',
      'THE OWNER\'S MARKUP',
      notes.length ? 'Numbered notes pinned on the plan:\n' + notes.join('\n') : 'Notes: none.',
      strokes.length ? 'Red-pen sketch strokes (read them as gestures: an arrow or line means move/extend toward, a loop means this area):\n' + strokes.join('\n') : 'Sketch strokes: none.',
      `Overall comment: ${comment ? `"${comment}"` : 'none.'}`,
      '',
      'RULES the revised plan must satisfy:',
      rulesText(RULES, FIREPLACE, layout.footprint),
      '',
      'Make the SMALLEST change that does what the markup asks: change room uses, swap rooms, remove or move a wall, or carve a small room out of a bigger one. Keep every other room exactly as it is (same rectangle, type and name).',
      'In "summary", list your changes as short numbered steps, e.g. "1. Turn Bedroom 1 into a kitchen. 2. Remove the wall between Living and Kitchen."',
      'Call check_layout with your rooms and fix every error it reports before you answer. Warnings are rule breaks to avoid if you can.',
      'Reply with only JSON in this shape:',
      '{"rooms": [{"type": "living", "name": "Living", "x": 0, "y": 0, "w": 15, "h": 12}, ...], "summary": "One or two plain sentences on what you changed.", "unmet": "Anything in the markup you could not do and why, or an empty string."}',
    ].join('\n');
  }

  // Check Claude's answer. Returns { ok, layout, warnings, errors, summary, unmet }.
  function checkAnswer(answer, validateLayout, footprint) {
    if (!answer || typeof answer !== 'object' || !Array.isArray(answer.rooms)) {
      return { ok: false, errors: ['The answer had no room list'], warnings: [] };
    }
    const names = new Set();
    const rooms = answer.rooms.map(r => r && ({
      type: String(r.type || ''), name: String(r.name || '').slice(0, 40),
      x: Number(r.x), y: Number(r.y), w: Number(r.w), h: Number(r.h),
    }));
    const dupes = rooms.filter(r => r && (names.has(r.name) || !names.add(r.name))).map(r => r.name);
    const v = validateLayout({ footprint, rooms });
    const errors = [...v.errors, ...dupes.map(n => `Two rooms are named "${n}"`)];
    return {
      ok: !errors.length, layout: errors.length ? null : v.layout, errors, warnings: v.warnings,
      summary: String(answer.summary || '').slice(0, 1000), unmet: String(answer.unmet || '').slice(0, 1000),
    };
  }

  // Next free revision id in a family: seed-5 -> seed5-rev-b (if a is taken), existing -> existing-rev-a.
  function nextRevisionId(familyKey, takenKeys) {
    const base = String(familyKey).replace(/^plan-/, '').replace(/[^A-Za-z0-9]+/g, '').toLowerCase() || 'plan';
    const stem = familyKey === 'existing' ? 'existing' : base;
    for (let i = 0; i < 26 * 27; i++) {
      const letter = i < 26 ? String.fromCharCode(97 + i) : String.fromCharCode(97 + Math.floor(i / 26) - 1) + String.fromCharCode(97 + (i % 26));
      const id = `${stem}-rev-${letter}`;
      if (!takenKeys.has(`plan-${id}`)) return { id, letter: letter.toUpperCase() };
    }
    return { id: `${stem}-rev-${Date.now()}`, letter: '?' };
  }

  return { roomAt, roomsAlong, strokePoints, buildRevisePrompt, checkAnswer, nextRevisionId };
});
