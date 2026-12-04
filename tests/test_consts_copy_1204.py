"""1.30.0: the engine constants kept in engine_const.json too, given back when an older version saved project.json without them."""
import json

from contour.core.project import Project


def _prj(tmp_path):
    prj = Project.create(str(tmp_path), "p")
    from contour.core.project import Cut
    return prj


def test_constants_come_back_after_an_older_version_dropped_them(tmp_path):
    prj = Project.create(str(tmp_path), "p")
    prj.engine_const = {"LNG": 1}
    prj.save()
    f = prj.folder / "project.json"
    side = prj.folder / "engine_const.json"
    assert json.loads(side.read_text(encoding="utf-8"))["project"] == {"LNG": 1}
    d = json.loads(f.read_text(encoding="utf-8"))
    d.pop("engine_const")                       # what 1.29 does on its save
    f.write_text(json.dumps(d), encoding="utf-8")
    p2 = Project.load(str(prj.folder))
    assert p2.engine_const == {"LNG": 1} and p2.consts_restored == 1


def test_constants_taken_out_on_purpose_stay_out(tmp_path):
    prj = Project.create(str(tmp_path), "p")
    prj.engine_const = {"LNG": 1}
    prj.save()
    prj.engine_const = {}
    prj.save()
    p2 = Project.load(str(prj.folder))
    assert p2.engine_const == {} and p2.consts_restored == 0


def test_a_project_without_constants_writes_no_file(tmp_path):
    prj = Project.create(str(tmp_path), "p")
    prj.save()
    assert not (prj.folder / "engine_const.json").exists()
