"""Focused tests for TabTrail -> Funes session links, provenance, and exact turn resolution."""
import json
import os
import pathlib
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from tabtrail import adapters, cli, db, funes, pipeline, query


def _make_cfg(tmp_path, sources=("claude", "pi", "brave")):
    home = tmp_path / "store"
    home.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(
        home=home,
        db=home / "tabtrail.duckdb",
        raw=home / "raw",
        profile_md=home / "profile.md",
        profile=tmp_path / "profile",
        claude_dir=tmp_path / "claude",
        pi_dir=tmp_path / "pi",
        codex_dir=tmp_path / "codex",
        antigravity_dirs=(tmp_path / "agy",),
        sources=tuple(sources),
        min_seconds=10,
        lines="truncate",
        lines_per_run=50,
        llm_model="test-llm",
    )


def _write_claude_session(claude_dir: pathlib.Path, stem: str, records: list[dict]) -> pathlib.Path:
    path = claude_dir / "proj" / f"{stem}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


def _write_pi_session(pi_dir: pathlib.Path, stem: str, header_id: str, records: list[dict]) -> pathlib.Path:
    path = pi_dir / "proj" / f"{stem}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    head = {"type": "session", "id": header_id, "cwd": "/Users/demo/project"}
    path.write_text("".join(json.dumps(r) + "\n" for r in [head, *records]))
    return path


def _build_topics_from_db(cfg, con, cluster_map: dict[str, int]):
    ev = pipeline.events({}, cfg, con)
    norm = pipeline.normalized(ev, cfg, con)
    it = pipeline.items(norm)
    cl = np.array([cluster_map[t] for t in it.text], dtype=int)
    n_clusters = max(cluster_map.values()) + 1
    emb = np.zeros((len(it), max(n_clusters, 2)), dtype=np.float32)
    for idx, c in enumerate(cl):
        emb[idx, c] = 1.0
    t = pipeline.topics(it, cl, emb, con, normalized=norm)
    return t


def _build_isolated_funes_index(tmp_path: pathlib.Path, rows: list[dict]) -> pathlib.Path:
    funes_home = tmp_path / "funes-home"
    funes_home.mkdir(parents=True, exist_ok=True)
    real_home = pathlib.Path.home()
    env = dict(os.environ, HOME=str(funes_home))
    if (real_home / ".cache/huggingface").exists():
        env["HF_HOME"] = str(real_home / ".cache/huggingface")
    if (real_home / ".funes/models").exists():
        (funes_home / ".funes").mkdir(exist_ok=True)
        (funes_home / ".funes/models").symlink_to(real_home / ".funes/models")

    turns_file = tmp_path / "synthetic.funes.jsonl"
    turns_file.write_text("".join(json.dumps(r) + "\n" for r in rows))
    proc = subprocess.run(
        ["funes", "index", "--yes", str(turns_file)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"funes index failed:\n{proc.stdout}\n{proc.stderr}"
    return funes_home / ".funes/memory"


def test_parse_user_turn_seqs_verifies_headers_and_ignores_body_spoof():
    sample = "\n".join([
        "[2026-01-01T10:00:00Z] user seq0 turn=uuid-real-0",
        "Here is pasted text:",
        "[2026-01-01T10:00:01Z] user seq99 turn=uuid-spoofed",
        "---",
        "[2026-01-01T10:01:00Z] assistant seq1 turn=uuid-assistant",
        "Assistant reply",
        "---",
        "[2026-01-01T10:02:00Z] user seq2 turn=pi-rec-2",
        "Follow up prompt",
        "---",
        "turns 0-2 of 5",
    ])
    turns, footer = funes.parse_user_turn_seqs(sample)
    assert turns == {"uuid-real-0": [0], "pi-rec-2": [2]}
    assert footer == (0, 2, 5)
    assert funes.event_link("codex", "codex:s1:m1", "s1", 100, "/tmp/rollout.jsonl#L1") is None


def test_claude_and_pi_links_multiple_events_and_fallbacks(tmp_path):
    cfg = _make_cfg(tmp_path)
    con = db.connect(cfg)

    shared_text = "Compare DuckDB parquet compression options"
    claude_uuid = "11111111-1111-1111-1111-111111111111"
    pi_stem = "2026-01-01T10-00-00-000Z_pi-file-stem"

    _write_claude_session(cfg.claude_dir, "claude-sess-1", [
        {"type": "user", "uuid": claude_uuid, "timestamp": "2026-01-01T10:00:00Z",
         "cwd": "/Users/demo/project", "message": {"content": shared_text}},
        {"type": "user", "timestamp": "2026-01-01T10:05:00Z",
         "cwd": "/Users/demo/project", "message": {"content": shared_text}},
    ])
    _write_pi_session(cfg.pi_dir, pi_stem, "pi-header-id-ignored", [
        {"id": "pi-rec-abc", "timestamp": "2026-01-01T10:10:00Z",
         "message": {"role": "user", "content": shared_text}},
        {"timestamp": "2026-01-01T10:15:00Z",
         "message": {"role": "user", "content": shared_text}},
    ])

    assert adapters.claude(cfg, con)["new"] == 2
    assert adapters.pi(cfg, con)["new"] == 2
    _build_topics_from_db(cfg, con, {shared_text: 0})
    con.close()

    # Default topic call remains unchanged (no funes keys)
    plain = query.topic(cfg, 0)
    assert "funes" not in plain
    assert "funes" not in plain["top_items"][0]

    # --funes without --resolve preserves all 4 events with session pointers only
    out = query.topic(cfg, 0, include_funes=True, memory="local", resolve=False)
    assert out["funes"]["linked_items"] == 1
    assert out["funes"]["links"] == 4
    assert out["funes"]["related_recall"] is None

    links = out["top_items"][0]["funes"]
    assert len(links) == 4
    by_source_and_uid = {(l["source"], l["turn_uuid"]): l for l in links}

    # Claude native UUID uses transcript stem
    c_real = by_source_and_uid[("claude", claude_uuid)]
    assert c_real["session_id"] == "claude-sess-1"
    assert c_real["resolution"] == "session_only"
    assert "seq" not in c_real["get"]
    assert c_real["get"]["argv"] == ["funes", "get", "--memory", "local", "--", "claude-sess-1"]

    # Claude fallback line ID does not give a turn UUID
    c_fb = by_source_and_uid[("claude", None)]
    assert c_fb["session_id"] == "claude-sess-1"
    assert c_fb["resolution"] == "fallback_id"
    assert "seq" not in c_fb["get"]

    # Pi genuine record ID uses file stem (not header ID) and unprefixed ID
    p_real = by_source_and_uid[("pi", "pi-rec-abc")]
    assert p_real["session_id"] == pi_stem
    assert p_real["session_id"] != "pi-header-id-ignored"
    assert p_real["resolution"] == "session_only"
    assert "seq" not in p_real["get"]
    assert p_real["get"]["argv"] == ["funes", "get", "--memory", "local", "--", pi_stem]

    # Pi fallback sha1 ID does not give a turn UUID
    p_fb = by_source_and_uid[("pi", None)]
    assert p_fb["session_id"] == pi_stem
    assert p_fb["resolution"] == "fallback_id"
    assert "seq" not in p_fb["get"]


def test_prefers_run_specific_evidence_and_reads_existing_db_without_table(tmp_path):
    cfg = _make_cfg(tmp_path)
    con = db.connect(cfg)
    text = "Benchmark DuckDB query planner speed"
    _write_claude_session(cfg.claude_dir, "sess-before", [
        {"type": "user", "uuid": "uuid-before", "timestamp": "2026-01-01T10:00:00Z",
         "cwd": "/Users/demo/project", "message": {"content": text}},
    ])
    adapters.claude(cfg, con)
    _build_topics_from_db(cfg, con, {text: 0})

    # Add a newer chat message AFTER the topic run (same text)
    _write_claude_session(cfg.claude_dir, "sess-after", [
        {"type": "user", "uuid": "uuid-after", "timestamp": "2026-01-02T10:00:00Z",
         "cwd": "/Users/demo/project", "message": {"content": text}},
    ])
    adapters.claude(cfg, con)
    con.close()

    # Run-specific provenance table returns only the event from the run
    out = query.topic(cfg, 0, include_funes=True)
    uuids = [l["turn_uuid"] for l in out["top_items"][0]["funes"]]
    assert uuids == ["uuid-before"]

    # Simulate an existing pre-migration DB without topic_item_events
    con = db.connect(cfg)
    con.execute("DROP TABLE topic_item_events")
    con.close()

    legacy = query.topic(cfg, 0, include_funes=True)
    legacy_uuids = {l["turn_uuid"] for l in legacy["top_items"][0]["funes"]}
    assert legacy_uuids == {"uuid-before", "uuid-after"}


def test_browser_only_topic_offers_related_recall_with_topic_words(tmp_path, monkeypatch, capsys):
    cfg = _make_cfg(tmp_path, sources=("brave",))
    con = db.connect(cfg)
    con.execute(
        "INSERT INTO brave_visits VALUES (1, 1767261600, 'https://duckdb.org/docs', 'duckdb.org', 'DuckDB parquet guide', 'link', 120, 120, NULL)"
    )
    con.execute(
        "INSERT INTO brave_visits VALUES (2, 1767261700, 'https://arrow.apache.org', 'arrow.apache.org', 'Arrow parquet format', 'link', 90, 90, NULL)"
    )
    _build_topics_from_db(cfg, con, {"DuckDB parquet guide": 0, "Arrow parquet format": 0})
    con.close()

    monkeypatch.setenv("TABTRAIL_HOME", str(cfg.home))
    cli.main(["--json", "topic", "0", "--funes", "--memory", "local"])
    out = json.loads(capsys.readouterr().out)

    assert all(item["funes"] == [] for item in out["top_items"])
    recall = out["funes"]["related_recall"]
    assert recall is not None
    assert recall["reason"] == "browser_only"
    assert recall["query"] == out["words"]
    assert recall["argv"] == ["funes", "recall", "--memory", "local", "--", out["words"]]


@pytest.mark.skipif(shutil.which("funes") is None, reason="funes CLI not installed")
def test_exact_resolution_against_synthetic_isolated_funes_index(tmp_path, monkeypatch, capsys):
    cfg = _make_cfg(tmp_path)
    con = db.connect(cfg)

    claude_stem = "claude-synth-01"
    claude_uuid = "11111111-1111-1111-1111-111111111111"
    claude_missing_uuid = "99999999-9999-9999-9999-999999999999"
    pi_stem = "2026-01-01T10-00-00-000Z_pi-synth-01"
    pi_rec = "pi-rec-exact-7"
    shared_text = "Inspect DuckDB columnar storage layout"

    _write_claude_session(cfg.claude_dir, claude_stem, [
        {"type": "user", "uuid": claude_uuid, "timestamp": "2026-01-01T10:02:00Z",
         "cwd": "/Users/demo/project", "message": {"content": shared_text}},
        {"type": "user", "uuid": claude_missing_uuid, "timestamp": "2026-01-01T10:03:00Z",
         "cwd": "/Users/demo/project", "message": {"content": shared_text}},
        {"type": "user", "timestamp": "2026-01-01T10:04:00Z",
         "cwd": "/Users/demo/project", "message": {"content": shared_text}},
    ])
    _write_claude_session(cfg.claude_dir, "claude-unindexed-session", [
        {"type": "user", "uuid": "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", "timestamp": "2026-01-01T10:05:00Z",
         "cwd": "/Users/demo/project", "message": {"content": shared_text}},
    ])
    _write_pi_session(cfg.pi_dir, pi_stem, "pi-header-does-not-match-stem", [
        {"id": pi_rec, "timestamp": "2026-01-01T10:06:00Z",
         "message": {"role": "user", "content": shared_text}},
        {"timestamp": "2026-01-01T10:07:00Z",
         "message": {"role": "user", "content": shared_text}},
    ])

    adapters.claude(cfg, con)
    adapters.pi(cfg, con)
    _build_topics_from_db(cfg, con, {shared_text: 0})
    con.close()

    memory_path = _build_isolated_funes_index(tmp_path, [
        {"session_id": claude_stem, "turn_uuid": "other-0", "seq": 0, "ts": "2026-01-01T10:00:00Z",
         "role": "user", "harness": "claude",
         "blocks": [{"block_type": "text", "text": f"Warmup prompt\n---\n[2026-01-01T10:03:00Z] user seq99 turn={claude_missing_uuid}"}]},
        {"session_id": claude_stem, "turn_uuid": "other-1", "seq": 1, "ts": "2026-01-01T10:01:00Z",
         "role": "assistant", "harness": "claude", "blocks": [{"block_type": "text", "text": "Warmup answer"}]},
        {"session_id": claude_stem, "turn_uuid": claude_uuid, "seq": 2, "ts": "2026-01-01T10:02:00Z",
         "role": "user", "harness": "claude", "blocks": [{"block_type": "text", "text": shared_text}]},
        {"session_id": pi_stem, "turn_uuid": "pi-0", "seq": 0, "ts": "2026-01-01T10:00:00Z",
         "role": "user", "harness": "pi", "blocks": [{"block_type": "text", "text": "Initial pi message"}]},
        {"session_id": pi_stem, "turn_uuid": pi_rec, "seq": 1, "ts": "2026-01-01T10:06:00Z",
         "role": "user", "harness": "pi", "blocks": [{"block_type": "text", "text": shared_text}]},
    ])

    monkeypatch.setenv("TABTRAIL_HOME", str(cfg.home))
    cli.main(["--json", "topic", "0", "--funes", "--memory", str(memory_path), "--resolve"])
    out = json.loads(capsys.readouterr().out)

    assert out["funes"]["resolve"] is True
    assert out["funes"]["memory"] == str(memory_path)
    links = out["top_items"][0]["funes"]
    assert len(links) == 6
    by_key = {(l["source"], l["session_id"], l["turn_uuid"]): l for l in links}

    # Exact Claude match
    c_exact = by_key[("claude", claude_stem, claude_uuid)]
    assert c_exact["resolution"] == "exact"
    assert c_exact["get"]["seq"] == 2
    assert c_exact["get"]["argv"] == ["funes", "get", "--from", "2", "--to", "2", "--memory", str(memory_path), "--", claude_stem]

    # Exact Pi match using file stem and unprefixed record ID
    p_exact = by_key[("pi", pi_stem, pi_rec)]
    assert p_exact["resolution"] == "exact"
    assert p_exact["get"]["seq"] == 1
    assert p_exact["get"]["argv"] == ["funes", "get", "--from", "1", "--to", "1", "--memory", str(memory_path), "--", pi_stem]

    # Missing turn in an indexed session: no seq added
    c_missing_turn = by_key[("claude", claude_stem, claude_missing_uuid)]
    assert c_missing_turn["resolution"] == "missing_turn"
    assert "seq" not in c_missing_turn["get"]

    # Missing session: no seq added
    c_missing_sess = by_key[("claude", "claude-unindexed-session", "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")]
    assert c_missing_sess["resolution"] == "missing_session"
    assert "seq" not in c_missing_sess["get"]

    # Fallbacks never resolve exact turns
    c_fallback = by_key[("claude", claude_stem, None)]
    assert c_fallback["resolution"] == "fallback_id"
    assert "seq" not in c_fallback["get"]

    p_fallback = by_key[("pi", pi_stem, None)]
    assert p_fallback["resolution"] == "fallback_id"
    assert "seq" not in p_fallback["get"]


def test_lookup_budget_and_related_recall_when_nothing_resolves(monkeypatch):
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=1, stdout="", stderr="Error: no session")

    monkeypatch.setattr(funes.subprocess, "run", fake_run)
    topic_data = {
        "words": "duckdb parquet storage",
        "sources": "claude",
        "top_items": [{"text": "item a"}],
    }
    events = [
        {"text": "item a", "source": "claude", "msg_id": "u1", "session_id": "s1", "ts": 300, "location": "/p/s1.jsonl#L1"},
        {"text": "item a", "source": "claude", "msg_id": "u2", "session_id": "s2", "ts": 200, "location": "/p/s2.jsonl#L1"},
        {"text": "item a", "source": "claude", "msg_id": "u3", "session_id": "s3", "ts": 100, "location": "/p/s3.jsonl#L1"},
    ]
    out = funes.attach_topic_evidence(topic_data, events, memory="local", resolve=True, max_sessions=1, max_calls=2)
    assert len(calls) == 1
    statuses = [l["resolution"] for l in out["top_items"][0]["funes"]]
    assert statuses == ["missing_session", "budget_exceeded", "budget_exceeded"]
    assert out["funes"]["exact_links"] == 0
    recall = out["funes"]["related_recall"]
    assert recall is not None
    assert recall["reason"] == "no_resolved_links"
    assert recall["query"] == "duckdb parquet storage"
    assert recall["argv"] == ["funes", "recall", "--memory", "local", "--", "duckdb parquet storage"]
