# Particle Curator 1.5

A local desktop viewer for manually editing 3D particle picks across a folder of
cryo-ET tomograms. Open one STAR, switch between volumes, and save one curated
STAR. The input STAR and tomograms are never modified. The app does not upload data.

## Start

Run on Unix (Linux/macOS) with **Conda** and a graphical desktop session.
From the repository or extracted `ParticleCurator` folder:

```sh
conda env create -f environment.yml
conda activate particle-curator
python particle_curator.py
```

If using an existing Python 3.10+ installation with Tk, you can instead install
NumPy and Pillow with `python -m pip install -r requirements.txt`. A headless
SSH session needs a working remote desktop or X11 display to run the GUI.

To try the two synthetic tomograms first:

```sh
python demo.py
python particle_curator.py --star demo_data/demo_particles.star --tomograms demo_data
```

In the demo, tomo_A's XY slice 28 contains an unmarked ring at roughly X=247,
Y=148. Add it, switch to tomo_B and remove a marked particle, then save once.
The two tomograms should show 5 and 3 picks after you reopen the exported STAR.

## Start manual picking without an input STAR

1. Click **New STAR…** (Ctrl+N). Choose a tomogram folder if one is not already open.
2. Select **RELION 4 — XYZ pixels** (default), or optionally RELION 5 centered Å.
   Enter the STAR coordinate pixel size in Å; the default is the active MRC's
   isotropic voxel size (or the first readable tomogram when none is open).
   Missing/anisotropic MRC sampling requires explicit input. E.g. 8 Å/voxel
   with a 2 Å STAR grid stores XYZ multiplied by 4. Each volume's calibrated
   voxel size is used separately; the STAR grid is fixed and zero-based.
   RELION 4 stores the selected value as `rlnTomoTiltSeriesPixelSize` in
   `data_optics` with a linked optics group. For downstream RELION 4 use the
   actual tilt-series coordinate sampling, not necessarily the binned MRC
   sampling. No actual tilt-series sampling is independently inferred.
   RELION 5 uses physical centered coordinates and stores the selected
   reference sampling as app-supported `rlnCoordinatePixelSize` metadata only
   (not a RELION 5-required field). Older binning-based projects still reopen.
3. Choose a new output `.star` filename. Existing files are never overwritten
   at creation. Volumes are named automatically using unique stems (relative
   filenames for duplicate stems). Verify names against your RELION tomogram set;
   manual mapping and per-volume pixel-size overrides remain available.
4. The viewer enters **Add** mode. Left-click to pick, switch volumes, define
   species, use Undo/Redo, and press Ctrl+S to write the selected output STAR.

The STAR is a coordinate list, not an extracted or refinement-ready particle
set. Only the explicitly selected sampling and a linking optics group are written; no CTF or extracted-image metadata are fabricated. Use the actual RELION tomogram
metadata and extraction workflow downstream. Keep the hidden sibling
`.NAME.star.manual-source.star` if you save curation sessions: it is the
unchanged empty baseline needed to restore edits. The exported STAR can be
opened independently without this source. Per-volume calibration overrides
remain session settings, not exported RELION metadata. Existing STAR imports
are unchanged.

## Curate

1. **Open STAR** and choose **Tomogram folder**. Subfolders are scanned for
   uncompressed real-valued `.mrc`, `.rec`, `.map` or `.mrcs` volumes.
2. Select a tomogram in the left list. Matching uses the paths inside the chosen
   folder or an unambiguous filename/stem. Use **Match volume / set STAR name**
   when names differ, when there are two versions of a reconstruction, or for a
   volume with no existing picks. For a new name, enter the exact identifier
   expected by your tomogram set. Unmatched STAR rows stay in the export.
3. Scroll to the particle's slice, then choose **Add** or **Remove** and click.
   Named species have distinct high-contrast colours. Unassigned input picks
   are bright cyan, new unassigned picks are magenta, and selected picks are
   yellow. A dark halo keeps the two-pixel rings legible on bright or dark
   tomograms. Selection does not enlarge the ring.
   **Active species diameter (Å)** is an editable physical diameter (default
   200 Å). Each species, including Unassigned, has its own diameter; selecting
   a species changes the field, not other species. All rings use their own
   species diameter. Rings follow zoom, voxel calibration and
   the current plane (elliptical in anisotropic voxel grids). The diameter is
   saved in curation sessions, not in the particle STAR. Old sessions with a
   single diameter use it as the default for all species. If sampling is unknown,
   a 12-screen-pixel preview is shown until voxel size is calibrated. Changing
   diameter is display-only; particle coordinates and center-click tolerance
   are unchanged.
   **Sphere sections** (on by default) shows the intersection of a 3D sphere
   with the current slice in XY, XZ or YZ. A 500 Å sphere has a 500 Å ring at
   its centre, a 400 Å ring 150 Å away, and no ring at or beyond 250 Å.
   The normal-axis voxel size determines the physical slice offset; in-plane
   sampling and zoom determine the rendered ellipse. Fractional centres are
   supported. All visible ring centres remain selectable. Turn Sphere sections
   off to restore the previous fixed-diameter slab markers (dashed away from
   the central slice). **Pick depth ±** controls that legacy display and centre-based
   slab lasso edits when that optional scope is selected. The default lasso
   follows the visible sphere intersections. It does not change the
   Z coordinate of a new pick. The sphere setting is saved in curation sessions.
   Unknown sampling falls back to the slab preview. Undo/redo work across all volumes.
   **Slab average ±** is a separate image control: 0 displays a single slice,
   1 averages three slices, 2 averages five, etc. The arithmetic mean is
   taken on raw densities along the current plane normal (Z for XY, Y for XZ,
   X for YZ), before contrast normalization. At volume edges only available
   slices are included; nonfinite voxels are ignored. The readout shows the
   actual slice count and range. This does not change ring geometry, picking
   depth, lasso scope or STAR coordinates. Saved sessions restore the image
   averaging independently of pick depth; older sessions default to one slice.
4. **Save STAR** saves all edits across all tomograms, not just the current view.
   It first asks for an output name. **Export → Save combined STAR as** saves a separate copy. Opening
   a different input STAR or closing the app prompts if edits are unsaved.

| Control | Shortcut |
| --- | --- |
| Inspect / Add / Remove / Assign mode | I / A / D / C |
| Remove a visible marker | Right-click near its centre, or select it and press Delete |
| XY / XZ / YZ | 1 / 2 / 3 |
| Step through slices | Wheel or Up / Down; Shift+wheel steps by five |
| Zoom / pan / fit | Ctrl+wheel / Shift+drag / F |
| New STAR | Ctrl+N |
| Undo / redo / save | Ctrl+Z / Ctrl+Y / Ctrl+S |

## Review, batch edit, and resume

### Linked views

With **Linked views** enabled, select an existing pick in **Inspect** mode.
The XY, XZ and YZ panes show a small crop around the same 3D centre.
Switch between a single slice and averaging **3, 5 or 7 slices** in each view
to see faint features. The averaging is for display only. It reads only the
small crops from the memory-mapped volume and does not change the main slice
or the pick. The panes also follow the current pick in the review queue.

### Review queue

1. Enable **Review queue**, select **Current tomogram** or **All tomograms**,
   and click **Next**. Only picks in matched volumes can be visited.
2. Choose a numeric STAR column to sort by score. With a cutoff, the queue
   starts with scores closest to it on either side. Without a cutoff, higher
   scores come first; missing scores come last. **Tomogram order** uses
   the tomogram name and original row order within each tomogram.
3. Mark picks **Keep**, **Reject**, or **Unsure**. Use **[** and **]** for
   previous/next, or **K**, **R**, and **U** to mark while the queue is open.
   **Pending only** skips all marked picks; uncheck it to revisit decisions.
   **Advance after marking** can be turned off.
4. A reject mark is not a deletion. **Remove rejected** applies an explicit
   batch removal to the chosen review scope. Cancel the confirmation to keep
   all rows. One Undo restores the batch.

Use **Mark tomogram reviewed** in the sidebar to check off a tomogram
independently of individual marks. Review marks and checkmarks are saved in
curation sessions, not in the exported STAR.

### Species browser

The left sidebar contains a persistent species list with coloured swatches,
a visibility column, particle counts in the current tomogram (Here) and
the entire project (All). Select a row or use F1–F9 (Unassigned first, then
class IDs in order) to change the active picking/assignment target.
Click On/Off in the Show column to toggle a single species; Show all resets
visibility and Show only active provides solo mode. Selecting a hidden
species reveals it. Rename and Colour customize the active named species;
the diameter field directly below the list applies only to the active species.
The viewer's active-species selector remains available for quick switching,
and Gallery opens the active species cutouts. Hidden species are protected
from ordinary click and lasso edits in every scope. The review queue may
explicitly reveal a particle when jumping to it. Visibility, colours and
diameters persist in curation sessions, not STAR metadata. Unassigned picks
retain cyan/magenta distinction; selected picks retain yellow highlighting.

### Particle gallery

Click **Gallery** beside the active species. A separate window shows cutouts
for that species (including Unassigned), not only the particles intersecting
the current slice. Choose Current tomogram or All tomograms, XY/XZ/YZ and a
1-, 3- or 5-slice mean. Each square covers 1.5× the species diameter in Å
and follows calibrated voxel size and corrected fractional coordinates.
Click a thumbnail to locate it in the main viewer. Gallery contents refresh
after picking, reassigning, deleting, undoing or changing active species.
Missing/unreadable tomograms or calibration are labelled rather than guessed.
Only 16 thumbnails per page are loaded incrementally, with at most two
gallery volume mappings at a time; no preloading of the dataset. The gallery
is optional and closed by default. It shows experimental central slices,
not aligned subtomogram averages.

### Batch lasso

Click **Lasso** (or press **L**) to open the inline toolbar and start drawing
immediately. The default **Visible particles** selects any rendered particle
whose projected centre is inside the lasso,
including spherical cross-sections on neighbouring slices. Hidden or
out-of-slice particles are not selected. Optional scopes **Current slice
centres**, **Centre slab** (Pick depth ± setting), and **Whole tomogram** retain
centre-based selection; whole-tomogram mode projects all depths, even
particles not visible in the overlay.

Choose **All species** (including unassigned) or **Active species** as
the source, then **Remove** or **Assign** in the toolbar. For Assign, select
the destination independently in **Assign to** (including Unassigned).
The destination may be hidden or different from the active species; source
visibility is still respected, even in Whole tomogram scope. This lets you
isolate a source species and reassign it without switching the active
species. Picks already in the destination are skipped. The preview names
the destination and warns when reassigned picks will become hidden.
Draw around particle centres; release to see the
highlighted preview and count, then press **Enter** or the count-labelled
action button to apply. **Clear** or **Esc** discards the preview. Draw again
without reopening settings; **L** or Esc with no preview exits. One Undo
reverses each applied batch. Changing the view, scope, action or species
invalidates a pending preview; a volume switch exits the tool. The scope,
source filter, action and destination are remembered in curation sessions, but pending
previews are never saved. The visible scope uses rendered screen coordinates
rather than rescanning the tomogram, and recolors only changed ring items
for the preview.

### Resumable sessions

**Session → Save curation session** writes a separate `.curation.json` file.
It stores pending STAR edits, review marks, reviewed tomograms, display
settings, last slice/zoom/pan per volume, and manual matches and pixel-size
overrides. **Open curation session** resumes these without modifying the
source STAR or copying any tomograms. Keep the original STAR and volumes:
if moved, you can locate them on reopen, and the original STAR must match
the saved checksum. Reopening starts a fresh Undo history. To pass picks
to RELION, still use **Save STAR** or **Export**.

## Label and export multiple species

- Click **New…** next to **Active species** to add a species name. **Add** tags
  new picks with that species; **Assign** tags existing picks when you click
  their markers. Choose **Unassigned** and use Assign to clear a label.
- Existing `rlnClassNumber` values become species (for example **Class 2**).
  Select one and click **Rename…** to give it a biological name. **Show only
  active** filters the overlay and also limits which picks you can click.
  Turn it off when assigning picks from a different species.
- **Save STAR** exports all picks in one file with `_rlnClassNumber` once
  species are defined. Class numbers are positive. If there are unassigned
  particles, they get a separate positive class ID for RELION compatibility.
  A comment records the names and unassigned ID so the app restores them
  on reopen. Other tools generally show just the class numbers.
- **Export → Export one STAR per species…** writes one STAR per nonempty species, plus an
  unassigned file if needed. Each holds only that species across all tomograms,
  with the original optics and other non-particle tables preserved. Use a new
  output folder to avoid filename collisions. Export does not replace the
  combined save or clear its unsaved-edits indicator.

The v1.2 interface uses the same Tk, NumPy and Pillow stack. Slice planes
stay memory-mapped; the viewer caches at most five normalized slices, up to
32 MiB total, and reuses the rendered image for particle-only changes.

## Check alignment before the first edit

- **Auto detection:** The app displays the sampling and its source. For volume
  voxel size it prefers a valid MRC header. If unavailable, it uses an explicit
  reconstruction pixel size in the loaded STAR, or computes tilt-series
  sampling × reconstruction binning when both are available. It warns if
  the header and STAR reconstruction metadata disagree. It uses matching
  tomogram or optics-group metadata where available, and does not treat the
  pixel size of extracted subtomograms as the coordinate grid.
- **RELION 5:** Reads `rlnCenteredCoordinateX/Y/ZAngst`. It uses the volume
  voxel size in Å and an origin at XYZ dimensions divided by two. If the
  volume sampling is unknown, the overlay and editing stay disabled until a
  size is provided. Use a reconstruction with the same physical centre and
  orientation as the STAR coordinates.
- **RELION pixel coordinates:** Reads `rlnCoordinateX/Y/Z`. The conversion
  divides STAR pixel coordinates (after subtracting the index base) by
  volume Å per voxel / STAR coordinate Å per pixel. If that ratio cannot
  be determined, it flags the fallback assumption of a 1:1 grid. This
  assumption can be wrong for binned or resampled reconstructions.
- **Pixel size…** lets you override the volume voxel size, STAR coordinate
  pixel size, and/or the ratio directly (for example **4** for unbinned
  picks on a 4× binned reconstruction). One value sets all axes; enter
  three values in XYZ order for anisotropic sampling. Pixel coordinates
  default to index base 0; set base 1 if your exporter uses it. Leave an
  override blank to restore auto-detection. Overrides apply per volume for
  the current session; they do not rewrite STAR calibration metadata.
- The viewer does not infer cropping, flips or shifts between datasets.
  Check the overlay against the reconstruction before editing. Slice numbers
  and displayed XYZ are zero-based; the top is the lowest row index.

### Refinement origins

**Apply shifts** is on by default for a STAR with origin columns. Turn it
off to see the raw picks. View selection, slice visibility, and removal all
use whichever position is shown. The viewer subtracts the origin shift,
rotated into the tomogram frame with `rlnTomoSubtomogramRot/Tilt/Psi` when these
angles are present, as in [RELION's tomography implementation](https://github.com/3dem/relion/blob/master/src/jaz/tomography/particle_set.cpp#L333-L372).

- Angstrom origins (`rlnOriginX/Y/ZAngst`) take precedence over legacy pixel
  origins. The viewer divides the physical shift by the displayed volume's
  voxel size.
- For legacy `rlnOriginX/Y/Z`, the viewer first converts the offset from its
  particle image grid using `rlnImagePixelSize` (including per-optics-group
  sampling), or available legacy calibration. If the scale is unknown, the
  affected picks stay at their raw positions and the viewer shows a warning.
  Set **Legacy origin pixel size** in **Pixel size** to supply or override it.
- This is a viewing option, not a recentering export. Saving retains the
  original coordinates and shifts for surviving picks; newly added picks have
  zero shifts.


The input must have a single 3D particle loop with `rlnTomoName` or
`rlnMicrographName` and one of the XYZ triplets above. If both triplets exist
the app uses centered Å, and the other triplet is left unknown for added picks.
Untouched particle rows keep their column values. Optics and other non-particle
tables are carried through. Whitespace/comments in the edited particle table may
change. For new picks, the app writes the name, coordinates, applicable optics
group, new IDs where present, and zero starting orientations/origin shifts.
Unknown optional metadata is written as `?`, not copied from another particle.
New picks in already-extracted tables need extraction before refinement;
they do not inherit image, CTF, motion or visibility data.

References: [RELION 5 particle set](https://relion.readthedocs.io/en/latest/Reference/STA/Datatypes/particle_set.html)
and [RELION 4 particle set](https://relion.readthedocs.io/en/release-4.0/Reference/STA/Datatypes/particle_set.html).

## Tests

`python -m unittest -v` runs STAR round trips, coordinate transforms, filename
matching, metadata detection, species exports, review and session state, and MRC axis/byte-order tests. Set `TEST_CURATOR_GUI=1` with a graphical
display to run the canvas workflows, including scored review, linked panes, lasso, and resuming a session.
