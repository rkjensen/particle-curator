# Particle Curator 1.3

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

## Curate

1. **Open STAR** and choose **Tomogram folder**. Subfolders are scanned for
   uncompressed real-valued `.mrc`, `.rec`, `.map` or `.mrcs` volumes.
2. Select a tomogram in the left list. Matching uses the paths inside the chosen
   folder or an unambiguous filename/stem. Use **Match volume / set STAR name**
   when names differ, when there are two versions of a reconstruction, or for a
   volume with no existing picks. For a new name, enter the exact identifier
   expected by your tomogram set. Unmatched STAR rows stay in the export.
3. Scroll to the particle's slice, then choose **Add** or **Remove** and click.
   Named species have distinct colours. Unassigned input picks are teal,
   unassigned new picks are pink, and the selection is highlighted.
   **Depth ±** controls the visibility of nearby slices, not the Z coordinate
   of a new pick. Dashed markers are on adjacent slices. Use Depth 0 for precise
   removal when picks overlap across slices. Undo/redo work across all volumes.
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
| Undo / redo / save | Ctrl+Z / Ctrl+Y / Ctrl+S |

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
matching, metadata detection, species exports and MRC axis/byte-order tests. Set `TEST_CURATOR_GUI=1` with a graphical
display to run the canvas workflow and edit the pixel-size override dialog as well.
