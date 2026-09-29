import pytest

from commentary.errors import ProjectError
from commentary.media.sources import acquire_source
from commentary.paths import slugify
from commentary.pipeline.checkpoint import run_stage
from commentary.storage.db import ProjectDB
from commentary.storage.workspace import PROJECT_SUBDIRS, Workspace


def test_workspace_layout_and_unique_names(tmp_path):
    a = Workspace.create(tmp_path, "My Video!")
    b = Workspace.create(tmp_path, "My Video!")
    assert a.root.name == "my-video" and b.root.name == "my-video-2"
    assert all((a.root / d).is_dir() for d in PROJECT_SUBDIRS)


@pytest.mark.parametrize("raw, slug", [("../../etc/passwd", "etc-passwd"), ("C:\\Users\\x", "c-users-x"), ("???", "project"), ("héllo wörld", "hello-world")])
def test_project_names_cannot_escape(tmp_path, raw, slug):
    assert slugify(raw) == slug
    ws = Workspace.create(tmp_path / "out", raw)
    assert ws.root.parent == (tmp_path / "out").resolve()


def test_open_requires_a_project(tmp_path):
    with pytest.raises(ProjectError, match="not a project"):
        Workspace.open(tmp_path)


def test_checkpoint_skips_reruns_and_records_failures(tmp_path):
    calls = []
    with ProjectDB(tmp_path / "p.db") as db:
        def act():
            calls.append(1)
            return "v"

        assert run_stage(db, "s", "h1", act).status == "ran"
        assert run_stage(db, "s", "h1", act).status == "cached" and len(calls) == 1
        assert run_stage(db, "s", "h2", act).status == "ran" and len(calls) == 2          # input changed
        assert run_stage(db, "s", "h2", act, force=True).status == "ran" and len(calls) == 3
        assert run_stage(db, "s", "h2", act, outputs_exist=lambda: False).status == "ran"  # output vanished

        def boom():
            raise RuntimeError("tts exploded")

        with pytest.raises(RuntimeError):
            run_stage(db, "s", "h3", boom)
        rec = db.get_stage("s")
        assert rec.status == "failed" and "tts exploded" in rec.error
        assert run_stage(db, "s", "h3", act).status == "ran"                                # resumes after failure
        assert db.get_stage("s").status == "done" and db.get_stage("s").error is None


def test_state_survives_reopening(tmp_path):
    with ProjectDB(tmp_path / "p.db") as db:
        db.set_project("demo", "/x.mp4")
        db.record_artifact("ingest", "media_manifest", "metadata/manifest.json", 12)
        run_stage(db, "ingest", "h", lambda: None)
    with ProjectDB(tmp_path / "p.db") as db:
        assert db.get_project()["name"] == "demo"
        assert db.get_stage("ingest").status == "done"
        assert db.list_artifacts()[0].path == "metadata/manifest.json"


def test_sources(tmp_path):
    f = tmp_path / "v.mp4"
    f.write_bytes(b"x")
    assert acquire_source(str(f)).path == f.resolve()
    with pytest.raises(ProjectError, match="does not exist"):
        acquire_source(str(tmp_path / "nope.mp4"))
    with pytest.raises(ProjectError, match="not a file"):
        acquire_source(str(tmp_path))
    with pytest.raises(ProjectError, match="not implemented yet"):
        acquire_source("https://www.youtube.com/watch?v=abc")
