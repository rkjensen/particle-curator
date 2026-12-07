"""RELION coordinate-table editing and memory-mapped MRC reads."""
from collections import defaultdict
from pathlib import Path
import math
import json
import operator
import os
import re
import struct
import tempfile

import numpy as np


NAME_COLUMNS = ("rlnTomoName", "rlnMicrographName")
CENTERED = tuple("rlnCenteredCoordinate" + a + "Angst" for a in "XYZ")
PIXELS = tuple("rlnCoordinate" + a for a in "XYZ")
VOLUME_EXTENSIONS = {".mrc", ".rec", ".map", ".mrcs"}
REFERENCES = {"rlnImageName", "rlnCtfImage", "rlnReconstructImageName",
              "rlnTomoVisibleFrames", "rlnTomoSubtomogramName", "rlnImageNameOriginal"}
SPECIES_COMMENT = re.compile(r"^# ParticleCurator species-map v1 ([^\r\n]*)\r?\n?", re.MULTILINE)
CLASS = "rlnClassNumber"
MANUAL_MARKER = "# ParticleCurator manual-picking v1"
MANUAL_SAMPLING_MARKER = "# ParticleCurator manual-picking v2"

ZERO_FIELDS = {p+a+s for p in ("rlnOrigin",) for a in "XYZ" for s in ("", "Angst", "Angstrom")}
ZERO_FIELDS |= {"rlnAngle"+a+s for a in ("Rot", "Tilt", "Psi") for s in ("", "Prior")}
ZERO_FIELDS |= {"rlnTomoSubtomogram" + a for a in ("Rot", "Tilt", "Psi")}
TOKEN = re.compile(
    r'''^;[^\n]*\n[\s\S]*?^;(?=[ \t\r\n]|$)|\#[^\n]*|'[^\n]*?'(?=\s|$)|"[^\n]*?"(?=\s|$)|[^\s]+''',
    re.MULTILINE,
)


def bare(t):
    return t and t[0] not in "'\";"


def value(t):
    return t[1:-1] if t.startswith(("'", '"')) else t


def quote(s):
    if not s:
        return "''"
    if (re.search(r'\s', s) or s[0] in "_#;\"'" or keyword(s)
            or s in {".", "?"}):
        for q in ["'", '"']:
            if not re.search(re.escape(q) + r"(?:\s|$)", s):
                return q + s + q
        raise ValueError("This tomogram name cannot be safely quoted in a RELION STAR file.")
    return s


def keyword(t):
    return bare(t) and (t.lower().startswith(("data_", "save_"))
                         or t.lower() in {"loop_", "stop_", "global_"})


def token_line(tokens):
    if any(t.startswith(";") for t in tokens):
        return "\n".join(tokens)
    return " ".join(tokens)


class StarProject:
    @classmethod
    def create_manual(cls, output, *, pixel_size, centered=False):
        """Create a coordinate-only STAR and immutable source for sessions."""
        output = Path(output).absolute()
        if output.suffix.lower() != ".star":
            raise ValueError("Choose a filename ending in .star.")
        pixel_size = float(pixel_size)
        if not math.isfinite(pixel_size) or pixel_size <= 0:
            raise ValueError("Pixel size must be positive and finite (Å).")
        # RELION 4 uses a pixel coordinate grid, conventionally the tilt-series
        # grid. The user selects its sampling; no extracted-image size or CTF
        # information is inferred. Centered Å coordinates have no pixel grid;
        # store the selected reference sampling separately in an app-supported
        # coordinate sampling field, not as measured tilt-series metadata.
        label = "rlnCoordinatePixelSize" if centered else "rlnTomoTiltSeriesPixelSize"
        cols = ("rlnTomoName",) + (CENTERED if centered else PIXELS) + ("rlnOpticsGroup",)
        text = f"{MANUAL_SAMPLING_MARKER}\n\ndata_optics\n\nloop_\n"
        text += "_rlnOpticsGroup #1\n_rlnOpticsGroupName #2\n" + f"_{label} #3\n"
        text += f"1 manual {pixel_size:.17g}\n\ndata_particles\n\nloop_\n"
        text += "".join(f"_{c} #{i}\n" for i,c in enumerate(cols,1))
        source = output.with_name("." + output.name + ".manual-source.star")
        created = []
        try:
            # Exclusive creation protects existing files and symlinks.
            for path in (source, output):
                with path.open("x", encoding="utf-8", newline="\n") as out:
                    created.append(path)
                    out.write(text)
                    out.flush()
                    os.fsync(out.fileno())
            return cls(source)
        except Exception:
            for path in reversed(created):
                path.unlink(missing_ok=True)
            raise

    @property
    def manual_binning(self):
        match = re.search(r"^" + re.escape(MANUAL_MARKER) + r" binning=([^\s]+)$",
                          self.text, re.MULTILINE)
        if match:
            try:
                factor = float(match[1])
                if math.isfinite(factor) and factor > 0:
                    return factor
            except ValueError:
                pass
        return None

    @property
    def has_manual_sampling(self):
        return MANUAL_SAMPLING_MARKER in self.text.splitlines()

    @property
    def display_name(self):
        name = self.path.name
        suffix = ".manual-source.star"
        if (self.has_manual_sampling or self.manual_binning is not None) and name.startswith(".") and name.endswith(suffix):
            return name[1:-len(suffix)]
        return name

    def __init__(self, path):
        self.path = Path(path)
        # Keep all text outside the selected particle table verbatim (including newlines).
        with self.path.open(encoding="utf-8-sig", newline="") as stream:
            self.text = stream.read()
        it = (m for m in TOKEN.finditer(self.text) if not m[0].startswith("#"))
        item = next(it, None)
        candidates = []
        optics = set()
        while item is not None:
            if item[0].lower() != "loop_":
                item = next(it, None)
                continue
            header = []
            end = item.end()
            item = next(it, None)
            while item is not None and item[0].startswith("_"):
                header.append(item[0][1:])
                end = item.end()
                item = next(it, None)
            cols = set(header)
            name = next((c for c in NAME_COLUMNS if c in cols), None)
            coords = CENTERED if set(CENTERED) <= cols else PIXELS if set(PIXELS) <= cols else None
            wanted = bool(name and coords)
            opt = "rlnOpticsGroup" in cols and "rlnOpticsGroupName" in cols
            rows = []
            start = None
            count = 0
            row = []
            while item is not None and not keyword(item[0]) and not (
                    count % max(1, len(header)) == 0 and item[0].startswith("_")):
                if start is None:
                    start = item.start()
                end = item.end()
                count += 1
                if wanted or opt:
                    row.append(item[0])
                    if len(row) == len(header):
                        if wanted:
                            rows.append(tuple(row))
                        if opt:
                            optics.add(value(row[header.index("rlnOpticsGroup")]))
                        row = []
                item = next(it, None)
            if wanted:
                if count % len(header) or len(cols) != len(header):
                    raise ValueError("The particle loop has duplicate columns or an incomplete row.")
                candidates.append((header, name, coords, rows, end if start is None else start, end))
        if len(candidates) != 1:
            raise ValueError("Expected one 3D particle loop with rlnTomoName (or rlnMicrographName) "
                             "and a complete RELION XYZ coordinate triplet. Found " + str(len(candidates)) + ".")
        self.cols, self.name_col, self.coord_cols, rows, self.start, self.end = candidates[0]
        self.ind = {c: i for i,c in enumerate(self.cols)}
        self.species = {}
        label_data = {}
        for match in SPECIES_COMMENT.finditer(self.text):
            try:
                meta = json.loads(match[1])
                names = meta["names"]
                if not isinstance(names, dict):
                    continue
                label_data = {int(k):v for k,v in names.items()
                              if k.isdecimal() and int(k)>0 and isinstance(v,str) and v.strip()}
                unassigned_id = meta.get("unassigned_id")
                if type(unassigned_id) is not int or unassigned_id <= 0:
                    unassigned_id = None
                break
            except (ValueError, KeyError, TypeError):
                continue
        else:
            unassigned_id = None
        self.species.update(label_data)
        self.classes = {}
        self.rows = dict(enumerate(rows))
        self.groups = defaultdict(set)
        self.xyz = {}
        self.names = set()
        self.by_id = {}
        self.optics = optics - {"?", "."}
        self.initial_n = self.next_id = len(rows)
        self.add_ids = set()
        self.undo_stack, self.redo_stack = [], []
        self.saved_mark = 0
        self.mark = self.revision = 0
        self.id_seed = 1
        self.particle_names = set()
        for i, row in self.rows.items():
            n = value(row[self.ind[self.name_col]])
            if n in {"", ".", "?"}:
                raise ValueError(f"Particle row {i+1:,} has no tomogram name.")
            try:
                xyz = tuple(float(value(row[self.ind[c]])) for c in self.coord_cols)
                if not all(map(math.isfinite, xyz)):
                    raise ValueError()
            except ValueError as exc:
                raise ValueError(f"Particle row {i+1:,} has an invalid coordinate.") from exc
            self.xyz[i] = xyz
            try:
                number = int(value(row[self.ind[CLASS]]))
            except (KeyError, ValueError):
                number = 0
            c = number if number > 0 and number != unassigned_id else 0
            self.classes[i] = c
            if c > 0:
                self.species.setdefault(c, f"Class {c}")
            self.groups[n].add(i)
            self.by_id[i] = n
            self.names.add(n)
            if "rlnTomoParticleName" in self.ind:
                pn = value(row[self.ind["rlnTomoParticleName"]])
                self.particle_names.add(pn)
            for k in ("rlnTomoParticleId", "rlnParticleId"):
                if k in self.ind:
                    try:
                        self.id_seed = max(self.id_seed, int(value(row[self.ind[k]])) + 1)
                    except ValueError:
                        pass

    @property
    def centered(self):
        return self.coord_cols == CENTERED

    @property
    def dirty(self):
        return self.mark != self.saved_mark

    @property
    def has_refs(self):
        return bool(REFERENCES.intersection(self.ind))

    def optics_for(self, name):
        if "rlnOpticsGroup" not in self.ind:
            return set()
        ix = self.ind["rlnOpticsGroup"]
        local = {value(self.rows[i][ix]) for i in self.groups[name]} - {"?", "."}
        if local:
            return local
        if self.optics:
            return self.optics
        return {value(r[ix]) for r in self.rows.values()} - {"?", "."}

    def _apply(self, i, data):
        if isinstance(i, tuple):
            for idx, state in zip(i, data):
                self._apply(idx, state)
            return
        if i is None:
            self.species = data.copy()
            return
        if data is None:
            del self.classes[i]
            del self.rows[i]
            del self.xyz[i]
            self.groups[self.by_id.pop(i)].remove(i)
            self.add_ids.discard(i)
        else:
            row, name, xyz, c = data
            self.rows[i], self.by_id[i], self.xyz[i] = row, name, xyz
            self.classes[i] = c
            self.groups[name].add(i)
            if i >= self.initial_n:
                self.add_ids.add(i)

    def _snapshot(self, i):
        return (self.rows[i], self.by_id[i], self.xyz[i], self.classes[i]) if i in self.rows else None

    def _change(self, i, data):
        if isinstance(i, tuple):
            prior = tuple(self._snapshot(idx) for idx in i)
        else:
            prior = self.species.copy() if i is None else self._snapshot(i)
        self.revision += 1
        self.undo_stack.append((i, prior, data, self.mark, self.revision))
        self.mark = self.revision
        self.redo_stack.clear()
        self._apply(i, data)

    def undo(self):
        if self.undo_stack:
            op = self.undo_stack.pop()
            self._apply(op[0], op[1])
            self.mark = op[3]
            self.redo_stack.append(op)

    def redo(self):
        if self.redo_stack:
            op = self.redo_stack.pop()
            self._apply(op[0], op[2])
            self.mark = op[4]
            self.undo_stack.append(op)

    def species_label(self, c):
        return "Unassigned" if c == 0 else self.species.get(c, f"Class {c}")

    def define_species(self, name, existing=None):
        name = name.strip()
        if not name or len(name)>80 or any(ord(c)<32 for c in name):
            raise ValueError("Enter a species name between 1 and 80 characters.")
        if name.casefold()=="unassigned" or any(
                n.casefold()==name.casefold() and k!=existing for k,n in self.species.items()):
            raise ValueError("That species name is already in use.")
        if existing is not None and existing not in self.species:
            raise ValueError("Select an existing species to rename.")
        n = existing if existing is not None else max(self.species, default=0)+1
        updated = {**self.species, n:name}
        if updated != self.species:
            self._change(None,updated)
        return n

    def assign(self, i, c):
        if c and c not in self.species:
            raise ValueError("Choose a defined species.")
        if i in self.rows and self.classes[i] != c:
            self._change(i,(self.rows[i],self.by_id[i],self.xyz[i],c))

    def add(self, name, xyz, optics=None, species=0):
        if species and species not in self.species:
            raise ValueError("Choose a defined species.")
        xyz = tuple(float(v) for v in xyz)
        if len(xyz) != 3 or not all(map(math.isfinite, xyz)):
            raise ValueError("Expected three finite coordinates.")
        fields = ["?"] * len(self.cols)
        fields[self.ind[self.name_col]] = quote(name)
        for c, v in zip(self.coord_cols, xyz):
            fields[self.ind[c]] = f"{v:.12g}"
        for c in ZERO_FIELDS.intersection(self.ind):
            fields[self.ind[c]] = "0"
        if "rlnOpticsGroup" in self.ind:
            choices = self.optics_for(name)
            if optics is None and len(choices) == 1:
                optics = next(iter(choices))
            if optics is None or optics in {"", "?", "."} or (choices and optics not in choices):
                raise ValueError("Choose a valid optics group for new particles.")
            fields[self.ind["rlnOpticsGroup"]] = quote(optics)
        pn = f"{name}/{self.id_seed}"
        while pn in self.particle_names:
            self.id_seed += 1
            pn = f"{name}/{self.id_seed}"
        for c in ("rlnTomoParticleId", "rlnParticleId", "rlnTomoParticleName"):
            if c in self.ind:
                fields[self.ind[c]] = quote(pn) if c.endswith("Name") else str(self.id_seed)
        self.particle_names.add(pn)
        self.id_seed += 1
        self.names.add(name)
        i = self.next_id
        self.next_id += 1
        self._change(i, (tuple(fields), name, xyz, species))
        return i

    def remove(self, i):
        if i in self.rows:
            self._change(i, None)

    @staticmethod
    def _unsigned_index(item, label):
        if isinstance(item, (bool, np.bool_)):
            raise ValueError(f"{label} must be a non-negative integer.")
        try:
            n = operator.index(item)
        except TypeError as exc:
            raise ValueError(f"{label} must be a non-negative integer.") from exc
        if n < 0:
            raise ValueError(f"{label} must be a non-negative integer.")
        return n

    def _live_batch_ids(self, ids):
        # Fully validate the input before creating or executing a history entry.
        unique = dict.fromkeys(self._unsigned_index(i, "Particle ID") for i in ids)
        return tuple(i for i in unique if i in self.rows)

    def remove_many(self, ids):
        """Remove the live, unique IDs as a single undoable edit."""
        selected = self._live_batch_ids(ids)
        if selected:
            self._change(selected, (None,) * len(selected))
        return len(selected)

    def assign_many(self, ids, species):
        """Reassign live, unique IDs in one edit; class 0 clears the assignment."""
        c = self._unsigned_index(species, "Species ID")
        if c and c not in self.species:
            raise ValueError("Choose a defined species.")
        selected = tuple(i for i in self._live_batch_ids(ids) if self.classes[i] != c)
        if selected:
            states = tuple((self.rows[i], self.by_id[i], self.xyz[i], c) for i in selected)
            self._change(selected, states)
        return len(selected)

    def _write(self, output, ids, *, filtered=False):
        output = Path(output)
        if output.resolve() == self.path.resolve():
            raise ValueError("Choose a new file name; the input STAR is never overwritten.")
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=output.parent, delete=False) as out:
            temporary = Path(out.name)
            try:
                if self.mark == 0 and not filtered:
                    out.write(self.text)
                else:
                    before, after = self.text[:self.start], self.text[self.end:]
                    # For an originally empty loop, retain the final label's #N.
                    if self.start == self.end:
                        comment = re.match(r"[ \t]+#[^\r\n]*", after)
                        if comment:
                            before += comment[0]
                            after = after[comment.end():]
                    before = SPECIES_COMMENT.sub("",before)
                    after = SPECIES_COMMENT.sub("",after)
                    use_classes = bool(self.species or CLASS in self.ind)
                    missing_id = max(self.species,default=0)+1 if (
                        use_classes and any(self.classes[i]==0 for i in ids)) else None
                    if before and not before.endswith("\n"):
                        before += "\n"
                    out.write(before)
                    if use_classes and CLASS not in self.ind:
                        out.write(f"_{CLASS} #{len(self.cols)+1}\n")
                    for i in ids:
                        fields = self.rows[i]
                        if use_classes:
                            c = str(self.classes[i] or missing_id)
                            if CLASS not in self.ind:
                                fields = fields + (c,)
                            else:
                                ix = self.ind[CLASS]
                                try:
                                    same = int(value(fields[ix])) == int(c)
                                except ValueError:
                                    same = False
                                if not same:
                                    fields = fields[:ix] + (c,) + fields[ix+1:]
                        out.write(token_line(fields) + "\n")
                    out.write(after)
                    if self.species or missing_id is not None:
                        # Keep textual names in a comment ignored by RELION.
                        payload = json.dumps({"names":self.species,"unassigned_id":missing_id},
                                             ensure_ascii=True,sort_keys=True)
                        out.write(f"\n# ParticleCurator species-map v1 {payload}\n")
                out.close()
                os.replace(temporary, output)
            finally:
                temporary.unlink(missing_ok=True)

    def save(self, output):
        self._write(output, sorted(self.rows))
        self.saved_mark = self.mark

    def export_species(self, folder):
        folder = Path(folder)
        by_class = defaultdict(list)
        for i in sorted(self.rows):
            by_class[self.classes[i]].append(i)
        if not by_class:
            raise ValueError("There are no particles to export.")
        outputs = []
        prefix = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(self.display_name).stem).strip("._-")[:48] or "particles"
        for c, ids in sorted(by_class.items()):
            label = self.species_label(c)
            slug = re.sub(r"[^a-zA-Z0-9]+", "_", label).strip("_").lower()[:48] or "species"
            dest = folder / f"{prefix}_class{c:03d}_{slug}.star"
            if dest.exists() or dest.is_symlink():
                raise FileExistsError(f"{dest.name} already exists. Choose another output folder.")
            outputs.append((dest,ids))
        for dest, ids in outputs:
            self._write(dest,ids,filtered=True)
        return [dest for dest,_ in outputs]


class Volume:
    """Read real scalar MRC (modes 0/1/2/6/12); normalize array axes to Z,Y,X."""
    def __init__(self, path):
        self.path = Path(path)
        size = self.path.stat().st_size
        with self.path.open("rb") as f:
            header = f.read(1024)
        if len(header) != 1024:
            raise ValueError("The file is smaller than an MRC header.")
        modes = {0:"i1", 1:"i2", 2:"f4", 6:"u2", 12:"f2"}
        endian_order = (">", "<") if header[212:214] == b"\x11\x11" else ("<", ">")
        chosen = None
        for e in endian_order:
            nx, ny, nz, mode = struct.unpack_from(e+"4i", header)
            extended = struct.unpack_from(e+"i", header, 92)[0]
            if mode not in modes or min(nx,ny,nz) < 1 or extended < 0:
                continue
            dtype = np.dtype(e + modes[mode])
            offset = 1024 + extended
            if nx*ny*nz*dtype.itemsize + offset <= size:
                chosen = (e, (nz,ny,nx), offset, dtype)
                break
        if chosen is None:
            raise ValueError("Not a supported uncompressed MRC volume (or the file is truncated).")
        e, shape, offset, dtype = chosen
        axes = struct.unpack_from(e+"3i", header, 64)[::-1]
        if axes == (0,0,0):
            axes = (3,2,1)
        if sorted(axes) != [1,2,3]:
            raise ValueError("The MRC axis mapping is invalid.")
        mx = struct.unpack_from(e+"3i", header, 28)
        lengths = struct.unpack_from(e+"3f", header, 40)
        self.voxel = np.array([a/b if b > 0 and math.isfinite(a) and a > 0 else np.nan
                               for a,b in zip(lengths,mx)])
        self.data = np.memmap(self.path, dtype=dtype, offset=offset, mode="r", shape=shape)
        self.data = self.data.transpose(tuple(axes.index(a) for a in (3,2,1)))
        self.dims = np.array(self.data.shape[::-1], dtype=float)

    def plane(self, axis, index):
        # Slice normal axis in XYZ. Remaining axes are retained in ZYX order.
        key = [slice(None)]*3
        key[2-axis] = index
        return self.data[tuple(key)]

    def mean_slab(self, axis, index, radius):
        """Arithmetic mean of real density in +/- radius slices, clipped at edges.

        Axis is XYZ, data is ZYX. Ignore nonfinite voxels per pixel. Read a
        plane at a time from the read-only memmap: memory does not grow with
        slab thickness. Radius zero preserves the original fast slice path.
        """
        if axis not in (0,1,2) or not 0 <= index < int(self.dims[axis]):
            raise ValueError("Invalid slab plane or index.")
        if not isinstance(radius,(int,np.integer)) or not 0 <= radius <= 100:
            raise ValueError("Slab radius must be an integer from 0 to 100.")
        if radius == 0:
            return self.plane(axis,index)
        lo=max(0,index-radius)
        hi=min(int(self.dims[axis]),index+radius+1)
        shape=self.plane(axis,index).shape
        total=np.zeros(shape,dtype=np.float32)
        count=np.zeros(shape,dtype=np.uint16)
        for k in range(lo,hi):
            src=np.asarray(self.plane(axis,k),dtype=np.float32)
            finite=np.isfinite(src)
            np.add(total,src,out=total,where=finite)
            count+=finite
        return np.divide(total,count,out=np.full_like(total,np.nan),where=count>0)


class Transform:
    def __init__(self, centered, dims, voxel, factor=1.0, base=0):
        self.centered, self.dims = centered, np.asarray(dims)
        self.voxel, self.factor, self.base = np.asarray(voxel), factor, base
        if centered and (not np.isfinite(self.voxel).all() or np.any(self.voxel <= 0)):
            raise ValueError("Enter the tomogram voxel size in Å to enable the overlay and picking.")
        self.factor = np.broadcast_to(np.asarray(factor, dtype=float), (3,))
        if not np.isfinite(self.factor).all() or np.any(self.factor <= 0):
            raise ValueError("Enter a positive STAR pixels per volume voxel.")

    def display(self, xyz):
        if self.centered:
            return np.asarray(xyz) / self.voxel + self.dims / 2
        return (np.asarray(xyz) - self.base) / self.factor

    def stored(self, xyz):
        if self.centered:
            return (np.asarray(xyz) - self.dims / 2) * self.voxel
        return np.asarray(xyz) * self.factor + self.base


def stem(name):
    return Path(str(name).replace("\\","/")).stem if Path(
        str(name).replace("\\","/")).suffix.lower() in VOLUME_EXTENSIONS else str(name).replace("\\","/").rsplit("/",1)[-1]


def manual_volume_names(root, files):
    """Use unique stems; disambiguate duplicate stems by relative filenames."""
    files = sorted(files)
    counts = defaultdict(int)
    for path in files:
        counts[path.stem.casefold()] += 1
    result, used = {}, set()
    for path in files:
        name = path.stem if counts[path.stem.casefold()] == 1 else path.relative_to(root).as_posix()
        if name.casefold() in used:
            name = path.relative_to(root).as_posix()
        candidate = name
        n = 2
        while candidate.casefold() in used:
            candidate = f"{name} [{n}]"
            n += 1
        quote(candidate)
        used.add(candidate.casefold())
        result[candidate] = path
    return result


def match_volumes(root, names, files):
    """Match exact relative names first, then unique basenames/stems; never fuzzy-match."""
    files = list(files)
    relative = defaultdict(list)
    by_stem = defaultdict(list)
    for f in files:
        relative[f.relative_to(root).as_posix().casefold()].append(f)
        by_stem[f.stem.casefold()].append(f)
    result = {}
    for n in names:
        portable = n.replace("\\","/").removeprefix("./")
        direct = relative.get(portable.casefold(), [])
        if Path(portable).is_absolute():
            direct = [f for f in files if f.as_posix().casefold() == portable.casefold()] or direct
        if len(direct) == 1:
            result[n] = direct[0]
            continue
        file_name = portable.rsplit("/", 1)[-1]
        hits = by_stem.get(stem(n).casefold(), [])
        exact_name = [f for f in hits if f.name.casefold() == file_name.casefold()]
        # Prefer folder-qualified stem when STAR stores a relative path without an extension.
        qualified = [f for f in hits if f.relative_to(root).with_suffix("").as_posix().casefold() ==
                     str(Path(portable).with_suffix("") if Path(portable).suffix.lower() in VOLUME_EXTENSIONS else Path(portable)).replace("\\","/").casefold()]
        if len(qualified) == 1:
            result[n] = qualified[0]
        elif len(exact_name) == 1:
            result[n] = exact_name[0]
        elif len(hits) == 1:
            result[n] = hits[0]
    claimed = defaultdict(list)
    for n,f in result.items():
        claimed[f].append(n)
    return {n:f for n,f in result.items() if len(claimed[f]) == 1}
