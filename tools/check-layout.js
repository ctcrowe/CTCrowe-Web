// Check a revised layout before saving it as a plan revision.
// Usage: node tools/check-layout.js path/to/layout.json
// The file holds { footprint, rooms: [{ type, name, x, y, w, h }] } in feet
// (the same shape as a markup's `layout` snapshot). Prints errors (can't be
// drawn), rule warnings, and what the drafter placed in each room.
const fs = require('node:fs');
const { validateLayout, houseArea } = require('../js/layout-generator.js');
const { draftLayout } = require('../js/plan-drafter.js');

const file = process.argv[2];
if (!file) {
  console.error('Usage: node tools/check-layout.js layout.json');
  process.exit(2);
}
const input = JSON.parse(fs.readFileSync(file, 'utf8'));
const v = validateLayout(input.layout || input);
if (v.errors.length) {
  console.log('ERRORS (cannot be drawn):');
  v.errors.forEach(e => console.log('  - ' + e));
  process.exit(1);
}
const draft = draftLayout(v.layout);
console.log(`OK: ${v.layout.rooms.filter(r => r.type !== 'outside').length} rooms, ${Math.round(houseArea(v.layout.rooms))} sf (footprint locked)`);
for (const r of draft.rooms) {
  const doors = draft.openings.filter(o => o.kind !== 'window' && o.rooms.some(x => x.id === r.id)).map(o => o.kind);
  const items = r.furniture.map(f => f.kind).join(', ') || '-';
  console.log(`  ${r.name.padEnd(18)} ${String(r.w).padStart(5)} x ${String(r.h).padEnd(5)} openings: ${doors.join(', ') || 'NONE'} | ${items}`);
}
if (v.warnings.length) {
  console.log('WARNINGS:');
  v.warnings.forEach(w => console.log('  - ' + w));
}
