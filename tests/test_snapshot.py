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
