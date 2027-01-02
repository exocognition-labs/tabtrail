import json
from types import SimpleNamespace

import pytest

from tabtrail import cli, db, snapshot


@pytest.fixture
def interest_map(tmp_path, monkeypatch):
    monkeypatch.setenv("TABTRAIL_HOME", str(tmp_path))
    cfg = SimpleNamespace(db=tmp_path / "tabtrail.duckdb")
    with db.connect(cfg) as con:
        con.execute("INSERT INTO runs VALUES (1, 1700000000, '{\"profile_md\":true}')")
        con.execute("""INSERT INTO topics VALUES
            (1, 3, 'Private project', 4, 5, 0.5, 1.3, 0.4, 'claude,pi', 'Private example'),
            (1, 9, 'Other project', 2, 4, 0.2, 0.6, 0.1, 'brave', 'https://private.example')""")
    return cfg


def test_portable_snapshot_from_cli(tmp_path, capsys, interest_map, monkeypatch):
    bundle = tmp_path / "bundle"
    cli.main(["--json", "export", str(bundle), "--label", "3=Approved project"])
    exported = json.loads(capsys.readouterr().out)
    assert exported["snapshot_id"] == snapshot.export(interest_map, tmp_path / "repeat", ["3=Approved project"])["snapshot_id"]

    monkeypatch.setenv("TABTRAIL_HOME", str(tmp_path / "reader"))
    cli.main(["--json", "snapshot", str(bundle)])
    result = json.loads(capsys.readouterr().out)
    assert [(row["label"], row["rank"], row["events"]) for row in result["topics"]] == [
        ("Approved project", 1, 5), ("", 2, 4)
    ]
    assert "Private" not in json.dumps(result)
    assert "https://" not in json.dumps(result)
    assert snapshot.show(bundle, topic_id=3)["topic"]["trend"] == "rising"
    assert len(snapshot.show(bundle, mode="fading", source="brave")["topics"]) == 1
    assert not (tmp_path / "reader" / "tabtrail.duckdb").exists()


def test_invalid_snapshots_fail(tmp_path, interest_map):
    bundle = tmp_path / "bundle"
    with pytest.raises(snapshot.SnapshotError, match="absent"):
        snapshot.export(interest_map, bundle, ["123=Absent"])
    snapshot.export(interest_map, bundle)
    with (bundle / snapshot.TABLE).open("ab") as file:
        file.write(b"unexpected")
    with pytest.raises(snapshot.SnapshotError, match="Invalid"):
        snapshot.read(bundle)


def test_hub_roundtrip_and_interrupted_download(tmp_path, interest_map, monkeypatch):
    from httpx import ReadTimeout

    from tabtrail import hub

    class FakeHub:
        def __init__(self):
            self.head = "a" * 40
            self.remote = tmp_path / "remote"
            self.remote.mkdir()
            self.private = True
            self.commits = 0
            self.lose_reply = False

        def dataset_info(self, repo, revision=None):
            files = [SimpleNamespace(rfilename=file.name) for file in self.remote.iterdir()]
            return SimpleNamespace(sha=revision or self.head, private=self.private, siblings=files)

        def create_commit(self, repo, operations, *, parent_commit, **kwargs):
            assert parent_commit == self.head
            self.commits += 1
            self.head = str(self.commits) * 40
            for operation in operations:
                (self.remote / operation.path_in_repo).write_bytes(operation.path_or_fileobj)
            if self.lose_reply:
                raise ReadTimeout("response interrupted after commit")
            return SimpleNamespace(oid=self.head)

    api = FakeHub()
    monkeypatch.setattr(hub, "_client", lambda: api)
    monkeypatch.setattr(hub, "_download", lambda _, repo, file, rev: api.remote / file)
    writer = SimpleNamespace(db=interest_map.db, home=tmp_path / "writer")
    reader = SimpleNamespace(home=tmp_path / "reader")
    bundle = tmp_path / "bundle"
    repo = "tester/private-map"
    approval = snapshot.export(writer, bundle)["snapshot_id"]
    with pytest.raises(snapshot.SnapshotError, match="Approve"):
        hub.push(writer, repo, bundle, "incorrect")
    api.private = False
    with pytest.raises(snapshot.SnapshotError, match="private"):
        hub.push(writer, repo, bundle, approval)
    assert api.commits == 0
    api.private = True
    first = hub.push(writer, repo, bundle, approval)
    assert first["changed"]
    assert not hub.push(writer, repo, bundle, approval)["changed"]
    assert api.commits == 1
    with pytest.raises(snapshot.SnapshotError, match="publishing mode"):
        hub.sync(writer, repo)
    hub.pull(reader, repo, first["revision"])
    cached = hub.cached(reader, repo)
    assert snapshot.show(cached)["topics"][0]["events"] == 5
    api.head = "b" * 40
    (api.remote / snapshot.TABLE).unlink()
    with pytest.raises(snapshot.SnapshotError, match="previous cache"):
        hub.pull(reader, repo)
    assert hub.cached(reader, repo) == cached

    api.remote = tmp_path / "metrics"
    api.remote.mkdir()
    api.lose_reply = True
    scheduled = hub.sync(writer, "tester/scheduled")
    assert scheduled["revision"] == api.head
    assert not hub.sync(writer, "tester/scheduled")["changed"]
    assert snapshot.show(api.remote)["topics"][0]["label"] == ""
    assert api.commits == 2


def test_secret_and_scanner_failure_never_reach_hub(tmp_path, interest_map, monkeypatch):
    from tabtrail import hub

    def unexpected():
        pytest.fail("the Hub should not be contacted")

    def missing(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(hub, "_client", unexpected)
    for label, match in [
        ("sk-1234567890abcdefgh", "possible secret"),
        ("Approved name", "scanner is unavailable"),
    ]:
        bundle = tmp_path / match.split()[0]
        approval = snapshot.export(interest_map, bundle, [f"3={label}"])["snapshot_id"]
        monkeypatch.setattr(hub.subprocess, "run", missing)
        with pytest.raises(snapshot.SnapshotError, match=match):
            hub.push(SimpleNamespace(home=tmp_path), "tester/private-map", bundle, approval)


def test_hub_refuses_to_overwrite_a_concurrent_update(tmp_path, interest_map, monkeypatch):
    from httpx import Request, Response
    from huggingface_hub.errors import HfHubHTTPError

    from tabtrail import hub

    class ConcurrentHub:
        head = "a" * 40
        attempts = 0

        def dataset_info(self, repo, revision=None):
            return SimpleNamespace(sha=self.head, private=True, siblings=[])

        def create_commit(self, repo, operations, *, parent_commit, **kwargs):
            assert parent_commit == self.head
            self.attempts += 1
            self.head = "b" * 40
            response = Response(409, request=Request("POST", "https://huggingface.co"))
            raise HfHubHTTPError("stale parent", response=response)

    api = ConcurrentHub()
    monkeypatch.setattr(hub, "_client", lambda: api)
    writer = SimpleNamespace(db=interest_map.db, home=tmp_path / "writer")
    bundle = tmp_path / "bundle"
    approval = snapshot.export(writer, bundle)["snapshot_id"]
    with pytest.raises(snapshot.SnapshotError, match="Dataset changed"):
        hub.push(writer, "tester/concurrent", bundle, approval)
    assert api.attempts == 1


def test_run_auto_sync_opt_in(tmp_path, monkeypatch):
    from tabtrail import hub

    class FakeDriver:
        def execute(self, want, inputs):
            return {step: {} for step in want}

    calls = []
    monkeypatch.setattr(cli, "build", lambda: FakeDriver())
    monkeypatch.setattr(hub, "sync", lambda cfg, repo, create=False: (calls.append((repo, create)) or {"repo": repo, "changed": True}))
    cfg = SimpleNamespace(db=tmp_path / "tabtrail.duckdb", sync_repo="")

    # Local-only by default
    out = cli.run(cfg, "profile_md")
    assert "sync" not in out and calls == []

    # Opt-in via config.sync_repo (TABTRAIL_SYNC_REPO)
    cfg_sync = SimpleNamespace(db=tmp_path / "tabtrail.duckdb", sync_repo="tester/metrics")
    out = cli.run(cfg_sync, "profile_md")
    assert out["sync"] == {"repo": "tester/metrics", "changed": True}
    assert calls == [("tester/metrics", True)]

    # Skipped on partial runs or --no-sync
    calls.clear()
    assert "sync" not in cli.run(cfg_sync, "events")
    assert "sync" not in cli.run(cfg_sync, "profile_md", no_sync=True)
    assert calls == []

    # Explicit --sync-repo overrides config
    out = cli.run(cfg, "profile_md", sync_repo="tester/override")
    assert out["sync"]["repo"] == "tester/override"
    assert calls == [("tester/override", True)]
