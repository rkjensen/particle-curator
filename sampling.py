"""Resolve tomogram and coordinate sampling without conflating extracted images.

RELION metadata definitions:
https://github.com/3dem/relion/blob/master/src/metadata_label.h
"""
from collections import defaultdict
from dataclasses import dataclass
import math

import numpy as np

from model import NAME_COLUMNS, TOKEN, keyword, value


TILT = "rlnTomoTiltSeriesPixelSize"
BIN = "rlnTomoTomogramBinning"
MICROGRAPH = "rlnMicrographPixelSize"
ORIGINAL_MICROGRAPH = "rlnMicrographOriginalPixelSize"
# Some third-party writers use explicit sampling labels. Keep these separate
# from the official tilt-series and extracted-image labels.
VOLUME_LABELS = ("rlnTomoTomogramPixelSize", "rlnTomogramPixelSize")
COORDINATE_LABELS = ("rlnCoordinatePixelSize", TILT, MICROGRAPH, ORIGINAL_MICROGRAPH)
ORIGIN_IMAGE = "rlnImagePixelSize"
ORIGIN_BINNING = "rlnTomoSubtomogramBinning"
DETECTOR = "rlnDetectorPixelSize"
MAGNIFICATION = "rlnMagnification"
FIELDS = frozenset((*VOLUME_LABELS, *COORDINATE_LABELS, BIN,
                    ORIGIN_IMAGE, ORIGIN_BINNING, DETECTOR, MAGNIFICATION))
OPTICS = "rlnOpticsGroup"
SCOPES = frozenset((*NAME_COLUMNS, OPTICS))


def _positive(v):
    try:
        n = float(v)
        return n if math.isfinite(n) and n > 0 else None
    except (ValueError, TypeError):
        return None


def _group(s):
    v = str(s)
    if v in ("", "None", ".", "?"):
        return None
    if v.isdecimal():
        return str(int(v))
    return v


def _vector(v, *, override=False):
    a = np.asarray(v, dtype=float)
    if a.ndim == 0:
        a = np.repeat(a, 3)
    if a.shape != (3,):
        raise ValueError("Pixel size must be one value or three XYZ values.")
    valid = (a > 0) & np.isfinite(a)
    if override and not np.all(valid):
        raise ValueError("Pixel size overrides must be positive finite values.")
    return np.where(valid, a, np.nan)


def _records(text):
    """Yield the relevant fields from loop rows and scalar metadata blocks."""
    stream = (m[0] for m in TOKEN.finditer(text.lstrip("\ufeff")) if not m[0].startswith("#"))
    tok = next(stream, None)
    scalar = {}
    block = ""
    relevant = FIELDS | SCOPES
    while tok is not None:
        lower = tok.lower()
        if lower == "loop_":
            header = []
            tok = next(stream, None)
            while tok is not None and tok.startswith("_"):
                header.append(tok[1:])
                tok = next(stream, None)
            if not header:
                continue
            fields = [(i, f) for i, f in enumerate(header) if f in relevant]
            n = len(header)
            row = []
            while tok is not None and not keyword(tok) and not (tok.startswith("_") and not row):
                row.append(tok)
                if len(row) == n:
                    if fields:
                        yield block, {f: value(row[i]) for i, f in fields}
                    row = []
                tok = next(stream, None)
            continue
        if lower.startswith("data_"):
            if scalar:
                yield block, scalar
                scalar = {}
            block = tok[5:]
        elif tok.startswith("_"):
            label = tok[1:]
            tok = next(stream, None)
            if tok is None or keyword(tok) or tok.startswith("_"):
                continue
            if label in relevant:
                scalar[label] = value(tok)
        tok = next(stream, None)
    if scalar:
        yield block, scalar


@dataclass(frozen=True)
class SamplingResult:
    volume: np.ndarray
    coordinate: np.ndarray | None
    volume_source: str
    coordinate_source: str
    warnings: tuple[str, ...]

    @property
    def factor(self):
        """STAR coordinate pixels per displayed voxel (XYZ); 1:1 if unknown."""
        if self.coordinate is None or not np.isfinite(self.volume).all():
            return np.ones(3, dtype=float)
        return self.volume / self.coordinate


class StarSampling:
    def __init__(self, star_text):
        self.by_tomo = defaultdict(lambda: defaultdict(set))
        self.by_group = defaultdict(lambda: defaultdict(set))
        self.tomo_groups = defaultdict(set)
        self.global_values = defaultdict(set)
        self.optics_groups = set()
        for block, row in _records(star_text):
            name = next((row[c] for c in NAME_COLUMNS if row.get(c) not in (None, "", ".", "?")), None)
            group = _group(row.get(OPTICS))
            if group:
                self.optics_groups.add(group)
            if name:
                if group:
                    self.tomo_groups[name].add(group)
                dst = self.by_tomo[name]
            elif group:
                dst = self.by_group[group]
            elif block.lower() in ("", "optics", "global", "particles", "general", "tomograms"):
                dst = self.global_values
            else:
                # The per-tomogram blocks in a tomogram set are named after
                # their tomogram and may not repeat the name in each row.
                dst = self.by_tomo[block]
            for label in FIELDS.intersection(row):
                n = _positive(row[label])
                if n is not None:
                    dst[label].add(n)

    @staticmethod
    def _unique(numbers):
        if not numbers:
            return None
        a, b = min(numbers), max(numbers)
        # Allow rounding in STAR exports, but never average distinct groups.
        return a if math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-6) else None

    def _get(self, label, name, groups):
        """Return (value, display source, conflict), most specific first."""
        vals = self.by_tomo.get(name, {}).get(label)
        if vals:
            x = self._unique(vals)
            return x, f"STAR {label} (tomogram)", x is None
        if groups:
            hits = [self.by_group.get(g, {}).get(label, set()) for g in groups]
            observed = set().union(*hits)
            if observed:
                x = self._unique(observed)
                if x is None:
                    return None, f"STAR {label} (optics)", True
                # If scoped to multiple groups, don't silently extrapolate a
                # value from just one group to all particles in a tomogram.
                if all(hits):
                    return x, f"STAR {label} (optics)", False
        vals = self.global_values.get(label)
        if vals:
            x = self._unique(vals)
            return x, f"STAR {label}", x is None
        return None, "", False

    def origin_metadata(self, label, name, optics_group):
        """Resolve legacy origin calibration, preserving per-optics-group scale."""
        group = _group(optics_group)
        if group is not None:
            group_values = self.by_group.get(group,{}).get(label)
            if group_values:
                return self._unique(group_values)
            # Do not infer this group's value from a different group in the same tomo.
            if len(self.tomo_groups.get(name,set()) - {group}):
                return self._unique(self.global_values.get(label))
        groups = {group} if group is not None else self.tomo_groups.get(name) or self.optics_groups
        return self._get(label,name,groups)[0]

    def resolve(self, name, header_xyz, optics_groups=(), *, volume_override=None, coordinate_override=None):
        """Resolve MRC voxel size in Å and STAR coordinate-grid Å/pixel."""
        if isinstance(optics_groups, (str, int)):
            optics_groups = (optics_groups,)
        groups = {_group(g) for g in optics_groups} - {None}
        groups = groups or self.tomo_groups.get(name) or self.optics_groups
        warnings = []
        cache = {}

        def get(label):
            if label not in cache:
                x, src, conflict = self._get(label, name, groups)
                if conflict:
                    warnings.append(f"Conflicting {src} values; no unique value was inferred.")
                cache[label] = (x, src, conflict)
            return cache[label]

        coordinate = None
        coordinate_source = "Unknown"
        if coordinate_override is not None:
            coordinate = _vector(coordinate_override, override=True)
            coordinate_source = "Manual override"
        else:
            for label in COORDINATE_LABELS:
                x, src, conflict = get(label)
                if x is not None:
                    coordinate = np.repeat(x, 3)
                    coordinate_source = src
                    if label == ORIGINAL_MICROGRAPH:
                        warnings.append("Using original-movie sampling for the STAR pixel grid; verify if the picks were binned.")
                    break
                if conflict:
                    break

        estimated, estimate_source = None, ""
        recon_conflict = False
        for label in VOLUME_LABELS:
            x, src, conflict = get(label)
            if x is not None:
                estimated, estimate_source = x, src
                break
            if conflict:
                recon_conflict = True
                break
        if estimated is None and not recon_conflict:
            tilt_size, _, _ = get(TILT)
            binning, _, _ = get(BIN)
            if tilt_size is not None and binning is not None and math.isfinite(tilt_size * binning):
                estimated = tilt_size * binning
                estimate_source = "STAR tilt-series sampling × reconstruction binning"

        header = _vector(header_xyz)
        known = np.isfinite(header)
        if volume_override is not None:
            volume = _vector(volume_override, override=True)
            volume_source = "Manual override"
        elif known.any():
            if estimated is not None and not np.all(np.isclose(header[known], estimated, rtol=.01, atol=.02)):
                values = "/".join(f"{n:g}" for n in header[known])
                warnings.append(f"MRC header ({values} Å) disagrees with STAR reconstruction ({estimated:g} Å); using the header where present.")
            if known.all():
                volume, volume_source = header, "MRC header"
            elif estimated is not None:
                volume, volume_source = np.where(known, header, estimated), f"MRC header + {estimate_source}"
            else:
                volume, volume_source = header, "Incomplete MRC header"
        elif estimated is not None:
            volume, volume_source = np.repeat(estimated, 3), estimate_source
        else:
            volume, volume_source = header, "Unknown"

        if not np.isfinite(volume).all():
            warnings.append("Reconstruction voxel size is incomplete; enter the size under Pixel size if known.")
        if coordinate is None or not np.isfinite(volume).all():
            warnings.append("STAR-to-volume pixel scale is unknown; the pixel-coordinate overlay assumes 1:1.")
        return SamplingResult(volume, coordinate, volume_source, coordinate_source, tuple(warnings))
