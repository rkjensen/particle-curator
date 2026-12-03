"""Portable, non-destructive JSON checkpoints for Particle Curator."""
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import tempfile

import numpy as np

from model import StarProject, TOKEN, keyword, value


_FORMAT = "particle-curator-session"
_VERSION = 1
_STATUSES = {"keep", "reject", "unsure"}


@dataclass
class SessionData:
    project: StarProject
    folder: Path | None
    reviews: dict[int, str]
    state: dict


def _fail(detail):
    raise ValueError(f"Invalid curation session: {detail}.")


def _mapping(obj, label):
    if not isinstance(obj, dict):
        _fail(f"{label} must be an object")
    return obj


def _sequence(obj, label):
    if not isinstance(obj, list):
        _fail(f"{label} must be a list")
    return obj


def _int(n, label, low=0):
    if type(n) is not int or n < low:
        _fail(f"{label} must be an integer ≥ {low}")
    return n


def _keys(items, label, low=0):
    result = {}
    for key, element in _mapping(items, label).items():
        if not isinstance(key, str) or re.fullmatch(r"0|[1-9][0-9]{0,20}", key) is None:
            _fail(f"{label} contains an invalid key")
        result[_int(int(key), label, low)] = element
    return result


def _unique_pairs(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            _fail(f"duplicate JSON key {k!r}")
        result[k] = v
    return result


def _constant(raw):
    _fail(f"nonfinite JSON value {raw!r}")


def _finite_float(raw):
    number = float(raw)
    if not math.isfinite(number):
        _fail("nonfinite JSON number")
    return number


def _jsonable(obj):
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return _jsonable(obj.item())
    if isinstance(obj, dict):
        if not all(isinstance(k, (str, Path)) for k in obj):
            _fail("viewer-state object keys must be strings or paths")
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [_jsonable(v) for v in obj]
    return obj


def _fingerprint_file(path, project=None):
    """Hash source bytes; ensure the on-disk contents still match a loaded project."""
    digest = sha256()
    with Path(path).open("rb") as stream:
        first = stream.read(3)
        digest.update(first)
        bom = first == b"\xef\xbb\xbf"
        if project is not None:
            normalized = sha256()
            if not bom:
                normalized.update(first)
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
            if project is not None:
                normalized.update(block)
    if project is not None and normalized.digest() != sha256(project.text.encode("utf-8")).digest():
        raise ValueError("The original STAR changed since the project was opened. "
                         "Reopen the original or restore the unchanged source before saving a session.")
    return digest.hexdigest()


def _load_payload(path):
    try:
        with Path(path).open(encoding="utf-8") as stream:
            doc = json.load(stream, object_pairs_hook=_unique_pairs, parse_constant=_constant,
                            parse_float=_finite_float)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("Invalid curation session: unreadable JSON.") from exc
    if not isinstance(doc, dict) or doc.get("format") != _FORMAT or type(doc.get("version")) is not int:
        _fail("not a Particle Curator session")
    if doc["version"] != _VERSION:
        _fail(f"unsupported session format version {doc['version']}")
    return doc


def _location(value, parent, label, *, optional=False):
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        _fail(f"missing or invalid {label} path")
    path = Path(value)
    return (path if path.is_absolute() else parent / path).resolve()


def _paths(doc, path):
    return (_location(doc.get("source"), path.parent, "source STAR"),
            _location(doc.get("folder"), path.parent, "tomogram folder", optional=True))


def read_session_paths(path):
    """Return original (STAR, tomogram folder) paths without opening those files."""
    path = Path(path).resolve()
    return _paths(_load_payload(path), path)


def _star_token(token):
    if not isinstance(token, str) or "\x00" in token or TOKEN.fullmatch(token) is None:
        _fail("an added particle has an invalid STAR field")
    if token.startswith("#") or token.startswith("_") or keyword(token):
        _fail("an added particle has an unquoted STAR syntax token")
    return token


def _decode_added(project, rows, species, next_id):
    result = {}
    for i, record in _keys(rows, "added rows", project.initial_n).items():
        if i >= next_id:
            _fail("an added particle ID is beyond the next ID")
        record = _mapping(record, "added row")
        fields = _sequence(record.get("fields"), "added row fields")
        if len(fields) != len(project.cols):
            _fail("an added particle has the wrong number of columns")
        row = tuple(_star_token(f) for f in fields)
        name = value(row[project.ind[project.name_col]])
        if name in {"", ".", "?"}:
            _fail("an added particle lacks a tomogram name")
        try:
            xyz = tuple(float(value(row[project.ind[c]])) for c in project.coord_cols)
        except (ValueError, KeyError) as exc:
            raise ValueError("Invalid curation session: an added particle has invalid XYZ.") from exc
        if not all(map(math.isfinite, xyz)):
            _fail("an added particle has nonfinite XYZ")
        c = _int(record.get("class"), "added class")
        if c and c not in species:
            _fail("an added particle has an undefined class")
        result[i] = (row, name, xyz, c)
    return result


def save_session(path, project, folder, *, reviews=None, state=None):
    """Write an atomic session checkpoint, leaving the input STAR untouched."""
    path = Path(path).resolve()
    source = project.path.resolve()
    if path == source or path.suffix.casefold() == ".star":
        raise ValueError("Choose a separate session filename, not a STAR file.")

    fingerprint = _fingerprint_file(source, project)
    base = StarProject(source)
    if base.text != project.text:
        raise ValueError("The original STAR changed while preparing the session.")
    changes = {str(i): c for i, c in project.classes.items()
               if i < project.initial_n and base.classes[i] != c}
    added = {str(int(i)): {"fields": list(project.rows[i]), "class": project.classes[i]}
             for i in sorted(project.add_ids)}
    reviews = {} if reviews is None else reviews
    for i, status in reviews.items():
        if isinstance(i, bool) or not isinstance(i, (int, np.integer)) or i < 0:
            _fail("a review has an invalid particle ID")
        if not isinstance(status, str) or status not in _STATUSES:
            _fail("a review status must be keep, reject or unsure")
    doc = {
        "format": _FORMAT, "version": _VERSION, "source": str(source),
        "source_sha256": fingerprint, "folder": str(Path(folder).resolve()) if folder is not None else None,
        "edit": {
            "deleted": [i for i in range(project.initial_n) if i not in project.rows],
            "added": added, "classes": changes, "species": {str(c): n for c,n in project.species.items()},
            "next_id": project.next_id, "id_seed": project.id_seed, "dirty": project.dirty,
        },
        "reviews": {str(int(i)): status for i, status in reviews.items() if i in project.rows},
        "state": _jsonable(_mapping({} if state is None else state, "viewer state")),
    }

    # Validate that this is serializable and ensure data reaches disk before replacing
    # a previous checkpoint. A failure during serialization leaves that file intact.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=path.parent, delete=False) as out:
            temporary = Path(out.name)
            json.dump(doc, out, sort_keys=True, ensure_ascii=False, allow_nan=False)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def load_session(path, *, source_override=None, folder_override=None):
    """Read and validate a checkpoint; reconstruct stable IDs against the same source."""
    path = Path(path).resolve()
    doc = _load_payload(path)
    source, folder = _paths(doc, path)
    if source_override is not None:
        source = Path(source_override).resolve()
    if folder_override is not None:
        folder = Path(folder_override).resolve()
    fingerprint = doc.get("source_sha256")
    if not isinstance(fingerprint, str) or re.fullmatch(r"[a-f0-9]{64}", fingerprint) is None:
        _fail("missing or invalid source checksum")
    if _fingerprint_file(source) != fingerprint:
        raise ValueError("The original STAR differs from the one used by this session. "
                         "Select the unchanged original STAR to restore edits safely.")
    if folder is not None and not folder.is_dir():
        if folder.exists():
            raise NotADirectoryError(20, "Tomogram folder is not a directory", str(folder))
        raise FileNotFoundError(2, "Tomogram folder was not found", str(folder))
    project = StarProject(source)
    if _fingerprint_file(source, project) != fingerprint:
        raise ValueError("The source STAR changed while opening the session.")

    edit = _mapping(doc.get("edit"), "edit data")
    new_species = _keys(edit.get("species"), "species", 1)
    if any(not isinstance(n, str) or not n.strip() or "\x00" in n for n in new_species.values()):
        _fail("invalid species name")
    deleted = set()
    for i in _sequence(edit.get("deleted"), "deleted rows"):
        i = _int(i, "deleted particle ID")
        if i >= project.initial_n or i in deleted:
            _fail("a deleted particle ID is duplicate or not in the original STAR")
        deleted.add(i)
    next_id = _int(edit.get("next_id"), "next particle ID", project.initial_n)
    id_seed = _int(edit.get("id_seed"), "next STAR particle ID", project.id_seed)
    added = _decode_added(project, edit.get("added"), new_species, next_id)
    changed_classes = _keys(edit.get("classes"), "changed classes")
    for i, c in changed_classes.items():
        _int(c, "changed class")
        if i >= project.initial_n or i in deleted or (c and c not in new_species):
            _fail("a class change targets a removed or unknown particle/species")
    reviews = _keys(doc.get("reviews"), "review statuses")
    for i, status in reviews.items():
        if not isinstance(status, str) or status not in _STATUSES:
            _fail("a review status must be keep, reject or unsure")
        if i in deleted or (i >= project.initial_n and i not in added):
            _fail("a review targets an unknown particle")
    state = _mapping(doc.get("state"), "viewer state")
    if type(edit.get("dirty")) is not bool:
        _fail("missing or invalid unsaved-edit flag")

    # The checkpoint starts a fresh undo history, but STAR export still sees the
    # reconstructed delta. Keep dirty and baseline/edited status independent:
    # undoing to the original after saving edits can itself be unsaved.
    modified = bool(deleted or added or changed_classes or new_species != project.species)
    for i in deleted:
        project._apply(i, None)
    for i, c in changed_classes.items():
        project._apply(i, (project.rows[i], project.by_id[i], project.xyz[i], c))
    for i, record in sorted(added.items()):
        project._apply(i, record)
        row, name, _, _ = record
        project.names.add(name)
        if "rlnTomoParticleName" in project.ind:
            project.particle_names.add(value(row[project.ind["rlnTomoParticleName"]]))
        for label in ("rlnTomoParticleId", "rlnParticleId"):
            if label not in project.ind:
                continue
            try:
                sig = int(value(row[project.ind[label]]))
            except ValueError:
                continue
            id_seed = max(id_seed, sig + 1)
    if any(c and c not in new_species for c in project.classes.values()):
        _fail("an existing particle has an undefined class")
    project.species = new_species
    project.next_id, project.id_seed = next_id, id_seed
    project.mark = int(modified)
    project.saved_mark = 1-project.mark if edit["dirty"] else project.mark
    project.revision = max(project.mark, project.saved_mark)
    return SessionData(project, folder, reviews, state)
