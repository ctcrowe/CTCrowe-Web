# 1603 Parker St layout options: roadmap and workflows

## The footprint is locked

The house footprint and outside dimensions do not change: 47' x 25' overall, less the
exterior-stair corner at the southwest (x 0 to 7.5, y 13 to 25, a room of type
`outside` in every layout). `validateLayout` rejects any change unless called with
`{ allowFootprintChange: true }`, which is only for an explicit request from the owner.
Revise now never changes it; a markup asking for more room gets an explanation instead.

## Fixed elements

- **Fireplace** on the north wall (x 4.5' to 9.5'): the room in front is a living space.
- **Interior stair** to the second floor (x 32' to 35.5', from the south wall, at least
  11' long): a room of type `stair` in every layout, opening off the hall.
  `validateLayout` rejects moving it unless `{ allowStairMove: true }`.
- **Second floor** (from the owner's note): two bedrooms of about 10' x 11' over the
  northeast (`UPPER` in `js/layout-generator.js`), shown dashed on every plan. The
  positions are an estimate; correct them when the owner marks them up.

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
