# 1603 Parker St layout options: roadmap and workflows

## Marking up plans (built, v3)

The published Artifact version of `house/index.html` (not ccrowe.com, which has no
storage) adds markup tools to the plan viewer:

- **Pen**: red sketch strokes on the plan, stored in feet.
- **Note**: numbered pins, each with a text note.
- **Overall comment**, then **Send to Claude Code**.

Each markup is saved to the Artifact's database in `markups/<id>` with a snapshot of the
plan it was drawn on (see the document shape in `js/plan-markup.js`). Revised plans live
in `plans/<id>` and show up as cards next to their parent ("Option 5 · Rev A"). A
revision can be marked up again.

### Processing open markups in Claude Code

1. Read open markups: `ArtifactData` `query` on collection `markups` where
   `status == "open"`.
2. For each one, read the `layout` snapshot, the notes (pin positions are in feet:
   x east, y south from the house NW corner) and the strokes (flat `[x0, y0, x1, y1, ...]`),
   and decide the revised room rectangles. Rooms must tile the 47' x 25' footprint on
   a 6" grid; bedrooms, bath and laundry need a wall on the hall.
3. Write the revised layout to a JSON file and run `node tools/check-layout.js file.json`.
   Fix any errors; explain any warnings you keep.
4. Save the revision: `ArtifactData` `set` on `plans/<rootkey>-rev-<letter>` (letters
   only, digits and hyphens in the id) with
   `{ name, parentKey, layout: { footprint, rooms }, markupId, note, createdAt }`.
   `parentKey` is the markup's `planKey` (`seed-5`, `plan-seed5-rev-a`, or `existing`).
5. Answer the markup: `ArtifactData` `update` on `markups/<id>` with
   `{ status: "resolved", response, revisionKey: "plan-<plan id>" }`, or
   `{ status: "declined", response }` when the request can't be met (say why).

Markups on the existing plan have `layout: null`. Answer those in `response`, or start a
revision from the closest generated option.

## Later: direct editing (v2, not built yet)

Edit a plan by hand in the page, with no Claude Code round trip:

- drag a wall to move it (both rooms resize, snapped to 6");
- change a room's type or name, or swap two rooms;
- change the program (bedrooms, baths, open kitchen) and regenerate around fixed rooms;
- the drafter redraws doors, windows and furniture after every edit, and
  `validateLayout` flags rule breaks live.

This would also work on ccrowe.com, since it needs no storage. Saving an edited plan as a
revision could reuse `plans/<id>` in the Artifact version.
