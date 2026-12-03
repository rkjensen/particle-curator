"""Non-destructive session save and resume regression tests."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from model import StarProject
from session import load_session, read_session_paths, save_session


SOURCE = """# test checkpoint with two volumes
data_particles
loop_
_rlnTomoName #1
_rlnCoordinateX #2
_rlnCoordinateY #3
_rlnCoordinateZ #4
_rlnTomoParticleId #5
_rlnClassNumber #6
alpha 1 4 9 11 1
alpha 2 5 10 12 1
beta 3 6 11 13 2
beta 4 7 12 14 2
"""


class SessionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "source.star"
        # Confirm actual raw-byte fingerprint handles UTF-8 BOM and CRLF.
        self.raw = b"\xef\xbb\xbf" + SOURCE.replace("\n","\r\n").encode()
        self.source.write_bytes(self.raw)
        self.volume_folder = self.root / "volumes"
        self.volume_folder.mkdir()
        self.session = self.root / "night-1.curation.json"

    def checkpoint(self, p, **kw):
        save_session(self.session,p,self.volume_folder,**kw)

    def test_roundtrip_delta_with_stable_ids_and_views(self):
        p = StarProject(self.source)
        a = p.define_species("ribosome",existing=1)
        b = p.define_species("membrane candidate")
        p.assign(3,a)
        p.remove(1)
        old_id = p.add("beta",[2.0,12.0,4.0],species=b)
        p.remove(old_id)  # Deliberate gap in the generated IDs.
        i = p.add("new tomogram",[1.5,12.75,3.0],species=b)
        state = {"active": ("star","beta"),"views": {
            self.volume_folder/"a.rec": {"cross": np.array([4.3,1,7]),"zoom": 1.75,
                                         "volume_override": np.float32(4.5)}},
                 "reviewed": ["alpha"], "mapping": {"beta":"b.rec"}}
        self.checkpoint(p,reviews={0:"keep",1:"reject",2:"reject",i:"unsure"},state=state)
        doc = json.loads(self.session.read_text())
        self.assertEqual(list(doc["edit"]["added"]),[str(i)])
        self.assertEqual(doc["edit"]["deleted"],[1])
        self.assertEqual(doc["edit"]["classes"],{"3":a})
        self.assertNotIn("'alpha 1 4 9'",self.session.read_text())
        self.assertEqual(self.source.read_bytes(),self.raw)
        self.assertEqual(read_session_paths(self.session),(self.source,self.volume_folder))

        restored = load_session(self.session)
        q = restored.project
        self.assertEqual(restored.folder,self.volume_folder)
        self.assertEqual(restored.reviews,{0:"keep",2:"reject",i:"unsure"})
        self.assertEqual(restored.state["active"],["star","beta"])
        self.assertEqual(restored.state["views"][str(self.volume_folder/"a.rec")]["cross"],[4.3,1,7])
        self.assertEqual(q.rows,p.rows)
        self.assertEqual(q.species,p.species)
        self.assertEqual(q.classes,p.classes)
        self.assertEqual(q.add_ids,{i})
        self.assertEqual(q.groups,p.groups)
        self.assertEqual(q.xyz,p.xyz)
        self.assertTrue(q.dirty)
        self.assertEqual(q.undo_stack,[])
        nxt = q.add("beta",[7,8,9],species=b)
        self.assertGreater(nxt,i)
        self.assertGreater(int(q.rows[nxt][q.ind["rlnTomoParticleId"]]),
                           int(q.rows[i][q.ind["rlnTomoParticleId"]]))
        out = self.root/"curated.star"
        q.save(out)
        reread = StarProject(out)
        self.assertEqual(len(reread.rows),len(q.rows))
        self.assertEqual(reread.species,q.species)
        self.assertEqual(self.source.read_bytes(),self.raw)

    def test_saved_edits_remain_clean_but_are_written_on_save_as(self):
        p = StarProject(self.source)
        p.remove(0)
        out = self.root / "first.star"
        p.save(out)
        self.assertFalse(p.dirty)
        self.checkpoint(p)
        q = load_session(self.session).project
        self.assertFalse(q.dirty)
        self.assertNotIn(0,q.rows)
        again = self.root / "second.star"
        q.save(again)
        self.assertEqual(again.read_bytes(),out.read_bytes())
        q.add("beta",[9,8,7])
        self.assertTrue(q.dirty)
        q.undo()
        self.assertFalse(q.dirty)

    def test_undo_to_original_after_export_remains_dirty(self):
        p = StarProject(self.source)
        p.remove(0)
        p.save(self.root/"first.star")
        p.undo()
        self.assertTrue(p.dirty)
        self.checkpoint(p)
        q = load_session(self.session).project
        self.assertTrue(q.dirty)
        self.assertEqual(q.mark,0)
        q.add("beta",[7,8,9])
        self.assertTrue(q.dirty)
        q.undo()
        self.assertTrue(q.dirty)

    def test_move_folder_and_source_and_reject_changed_source(self):
        p = StarProject(self.source)
        self.checkpoint(p)
        elsewhere = self.source.rename(self.root/"other.star")
        new_folder = self.volume_folder.rename(self.root/"moved volumes")
        with self.assertRaises(FileNotFoundError) as missing:
            load_session(self.session)
        self.assertEqual(Path(missing.exception.filename),self.source)
        with self.assertRaises(FileNotFoundError) as missing_folder:
            load_session(self.session,source_override=elsewhere)
        self.assertEqual(Path(missing_folder.exception.filename),self.volume_folder)
        data = load_session(self.session,source_override=elsewhere,folder_override=new_folder)
        self.assertEqual(data.project.path,elsewhere)
        self.assertEqual(data.folder,new_folder)
        elsewhere.write_bytes(self.raw+b"# altered\r\n")
        with self.assertRaisesRegex(ValueError,"differs"):
            load_session(self.session,source_override=elsewhere,folder_override=new_folder)
        self.source.write_bytes(self.raw+b"# changed after open\n")
        with self.assertRaisesRegex(ValueError,"changed since"):
            self.checkpoint(p)

    def test_malformed_and_atomic_failure(self):
        p = StarProject(self.source)
        i = p.add("beta",[1.5,12.75,3.0],species=1)
        self.checkpoint(p)
        before = self.session.read_bytes()
        with self.assertRaises(ValueError):
            self.checkpoint(p,state={"bad": float("nan")})
        self.assertEqual(self.session.read_bytes(),before)
        with self.assertRaises(ValueError):
            save_session(self.source,p,self.volume_folder)
        self.assertEqual(self.source.read_bytes(),self.raw)
        for change in (
                lambda d: d["edit"]["deleted"].append(10000),
                lambda d: d["edit"]["added"][str(i)]["fields"].__setitem__(1,"+inf"),
                lambda d: d["edit"]["added"][str(i)]["fields"].__setitem__(2,"data_bad"),
                lambda d: d["edit"]["added"][str(i)].__setitem__("class",88),
                lambda d: d["reviews"].__setitem__("999999","keep"),
                lambda d: d.__setitem__("version",100)):
            with self.subTest(change=change):
                doc = json.loads(before)
                change(doc)
                self.session.write_text(json.dumps(doc))
                with self.assertRaisesRegex(ValueError,"Invalid curation session"):
                    load_session(self.session)
        self.session.write_text('{"format": "particle-curator-session", "format": "x"}')
        with self.assertRaisesRegex(ValueError,"duplicate JSON key"):
            load_session(self.session)


if __name__ == "__main__":
    unittest.main()
