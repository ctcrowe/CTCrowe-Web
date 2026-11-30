# 1603 Parker St layout options: roadmap and workflows

## The footprint is locked

The house footprint and outside dimensions do not change: 47' x 25' overall, less the
exterior-stair corner at the southwest (x 0 to 7.5, y 13 to 25, a room of type
`outside` in every layout). `validateLayout` rejects any change unless called with
`{ allowFootprintChange: true }`, which is only for an explicit request from the owner.
Revise now never changes it; a markup asking for more room gets an explanation instead.

## Fixed elements

- **Fireplace** on the north wall (x 4.5' to 9.5'): the room in front is a living space.
- **Split level:** east of x = 35.5' is the lower wing, half a story down, with the
  second floor above it. No room crosses that line (`LEVEL_X`).
- **Stair core** (main floor x 32' to 35.5', y 11' to 25'): the flight UP runs east,
  over the lower wing's edge, to the second-floor landing at 37.5'; the flight DOWN runs
  south to the lower wing. Fixed; `validateLayout` rejects moving it unless `{ allowStairMove: true }`.
- **Main-floor hall** (y 11' to 16'): reaches both flights and the living spaces.
- **Lower wing:** rooms stacked north to south, entered at the foot of the stair
  down. Walk-through rule: through a family room, or a bedroom only to its own bath.
- **Second floor** (from the owner's sketch): over the east end from x 37.5', a bedroom
  at each end and a landing band between (`UPPER`). Drawn dashed (Upstairs layer).
  The landing band holds the landing and two bedroom closets, one opening into each bedroom.

## Options are small changes (`js/layout-edits.js`)

Options start from `EXISTING_ROOMS`, today's house as rectangles (shown as "Existing
(simplified)"), and apply 1 to 3 edits: change a use, swap two uses, rearrange several uses,
remove a wall, move a wall, or carve a small room out of a bigger one. Each edit must keep the
plan valid and walkable, keep one kitchen, a full bath, a living space and a ground-floor
bedroom, and add no kind of rule problem the existing house doesn't have. Revisions for markups
are built the same way with `applyEdits([...])` and store their change list and highlights.
The full-redesign generator (`generateLayout`) is still in the code but no longer shown.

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

### Revise now (in the page)

On generated plans and revisions, **Revise now** sends the plan, the notes (tagged with
the room each sits in), the strokes and the comment to Claude through the Artifact's
`sample` capability, on the viewer's own Claude account. Claude gets a `check_layout`
tool (`validateLayout`) to test its plan, the page checks the answer again (one
correction round at most), then saves it to `plans/<id>` and logs the markup as
resolved with `answeredBy: "revise-now"`. Prompt and answer checks: `js/plan-revise.js`.
It can only rearrange rooms within the current rules; rule or code changes (like the
fireplace anchor) still go through Claude Code.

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
   `{ status: "resolved", response, revisionKeys: ["plan-<plan id>", ...] }`, or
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
