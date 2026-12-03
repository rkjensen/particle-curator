"""Refinement-origin overlays in RELION's tomogram frame."""
import math

import numpy as np

from model import value
from sampling import OPTICS, ORIGIN_IMAGE, ORIGIN_BINNING, DETECTOR, MAGNIFICATION, TILT


ANGST = tuple(("rlnOrigin"+a+"Angst", "rlnOrigin"+a+"Angstrom") for a in "XYZ")
LEGACY = tuple("rlnOrigin"+a for a in "XYZ")
SUBTOMO = tuple("rlnTomoSubtomogram"+a for a in ("Rot","Tilt","Psi"))


def finite(token):
    try:
        x = float(value(token))
        return x if math.isfinite(x) else None
    except (ValueError,TypeError):
        return None


def to_tomogram_frame(v, angles):
    """Apply RELION's passive ZYZ subtomogram rotation.

    Use the source convention Rz(-psi) Ry(-tilt) Rz(-rot), not the
    particle Euler angles.
    """
    if not any(angles):
        return v
    phi, theta, psi = (-math.radians(a) for a in angles)
    a, b = math.cos(phi), math.sin(phi)
    x, y, z = v
    x, y = a*x - b*y, b*x + a*y
    a, b = math.cos(theta), math.sin(theta)
    x, z = a*x + b*z, -b*x + a*z
    a, b = math.cos(psi), math.sin(psi)
    return (a*x - b*y, b*x + a*y, z)


def valid_voxel(voxel, coordinate, factor, centered):
    voxel = np.asarray(voxel)
    if not centered and coordinate is not None:
        voxel = np.where(np.isfinite(voxel) & (voxel>0), voxel,
                         np.asarray(coordinate) * factor)
    return voxel if np.isfinite(voxel).all() and (voxel > 0).all() else None


class OriginShifts:
    """Calculate physical shifts on demand, cached for the active tomogram."""

    def __init__(self, project, sampling):
        self.project, self.sampling = project,sampling
        self.ind = project.ind
        self.has_origins = any(c in self.ind for c in LEGACY) or any(
            c in self.ind for names in ANGST for c in names)
        self.has_legacy = any(c in self.ind for c in LEGACY)
        self._scope = None
        self._rows = {}

    def _value(self, row, field):
        ix = self.ind.get(field)
        return finite(row[ix]) if ix is not None else None

    def _angstrom(self, row):
        result = []
        for alternatives in ANGST:
            vals = (self._value(row,c) for c in alternatives)
            result.append(next((v for v in vals if v is not None), None))
        return result

    def _legacy_scale(self, row, name, override):
        if override is not None:
            return override
        group = value(row[self.ind[OPTICS]]) if OPTICS in self.ind else None

        def get(c):
            q = self._value(row,c)
            if q is not None and q > 0:
                return q
            return self.sampling.origin_metadata(c, name, group)

        image = get(ORIGIN_IMAGE)
        if image is not None:
            return image
        tilt, binned = get(TILT), get(ORIGIN_BINNING)
        if tilt is not None and binned is not None:
            size = tilt*binned
            return size if math.isfinite(size) else None
        detector, mag = get(DETECTOR), get(MAGNIFICATION)
        if detector is not None and mag is not None:
            size = (detector/mag)*10000.
            return size if math.isfinite(size) else None
        return None

    def _row_origin(self, i, name, override):
        row = self.project.rows[i]
        offset = self._angstrom(row)
        if any(v is not None for v in offset):
            # A real Angstrom vector takes precedence. Do not mix units across axes.
            offset = tuple(v or 0. for v in offset)
        else:
            offset = tuple(self._value(row,k) or 0. for k in LEGACY)
            if not any(offset):
                return (0.,0.,0.), False
            scale = self._legacy_scale(row,name,override)
            if scale is None:
                return (0.,0.,0.), True
            if np.isscalar(scale):
                scale = (scale,)*3
            offset = tuple(a*b for a,b in zip(offset,scale))
        if not any(offset):
            return offset, False
        angles = tuple(self._value(row,c) or 0. for c in SUBTOMO)
        result = to_tomogram_frame(offset,angles)
        if not all(map(math.isfinite,result)):
            return (0.,0.,0.), True
        return result, False

    def corrected(self, ids, xyz, name, voxel, *, legacy_override=None):
        """Correct displayed XYZ voxels; return positions, missing scale counts."""
        if not self.has_origins or len(ids)==0:
            return xyz, 0, 0
        override = None if legacy_override is None else tuple(
            np.broadcast_to(np.asarray(legacy_override,dtype=float), (3,)))
        scope = name,override
        if scope != self._scope:
            self._scope = scope
            self._rows.clear()
        if len(self._rows) > max(1000, 2*len(ids)):
            # Discard stale entries after an extended series of removals.
            live = set(ids)
            self._rows = {i:r for i,r in self._rows.items() if i in live}
        offsets, missing_legacy = [],0
        for i in ids:
            if i not in self._rows:
                self._rows[i] = self._row_origin(i,name,override)
            v, missing = self._rows[i]
            offsets.append(v)
            missing_legacy += missing
        offsets = np.asarray(offsets)
        if voxel is None:
            return xyz, missing_legacy,int(np.count_nonzero(np.any(offsets!=0,axis=1)))
        return xyz - offsets/voxel, missing_legacy,0
