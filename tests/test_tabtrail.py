"""Simple checks for the filters, the brave adapter and the topic writes."""
import json, os, sqlite3
from types import SimpleNamespace
import duckdb, numpy as np, pandas as pd, pytest
from tabtrail import adapters, config, db, pipeline, query

def test_secrets_are_redacted():
    assert adapters._redact("my key is sk-abcdefghijklmnop1234 ok") == "my key is [secret] ok"
    assert adapters._redact("ghp_" + "a" * 24) == ""          # only a secret: drop the message
    assert adapters._redact("how do I sort a list in python") == "how do I sort a list in python"

@pytest.mark.parametrize("text", ["Task: review the diff", "You are a code reviewer", "Plannotator Inbox: new card"])
def test_agent_written_messages_are_dropped(text):
    assert adapters.AGENT_WRITTEN.search(text)

@pytest.mark.parametrize("text, is_ack", [("continue", True), ("try again please", True),
                                          ("google cloud run pricing", False), ("now fix the parser bug", False)])
def test_replies_are_not_interests(text, is_ack):
    assert bool(pipeline.ACK.match(text)) == is_ack

def test_page_titles_are_cleaned():
    assert pipeline._clean_title("(3) Rust ownership explained - YouTube") == "Rust ownership explained"
    assert pipeline.BRAND_ONLY.match("LinkedIn")

def test_long_chat_gets_cached_line_or_first_words():
    long_text = " ".join(f"w{i}" for i in range(40))
    e = pd.DataFrame({"kind": ["chat", "chat", "page"], "text": [long_text, long_text + " x", long_text]})
    out = pipeline._with_lines(e, {long_text: "cached line"})
    assert list(out.line) == ["cached line", pipeline._first_words(long_text), long_text]

@pytest.mark.parametrize("ratio, trend", [(1.25, "rising"), (1.24, "steady"), (0.81, "steady"), (0.8, "fading")])
def test_trend_is_the_same_in_python_and_sql(ratio, trend):
    assert pipeline._trend(ratio) == trend
    assert duckdb.sql(f"select {query.TREND} from (select {ratio} as trend_ratio)").fetchall()[0][0] == trend

def test_score_halves_every_seven_days():
    # 1 h today, 2 h 14 days ago, 4 h 60 days ago: 1×1 + 2×0.25 + 4×0.5^(60/7) = 1.511
    import time
    now, day = time.time(), 86400
    e = pd.DataFrame({"line": ["rust"] * 3, "attention_s": [3600.0, 7200.0, 14400.0], "ts": [now, now - 14 * day, now - 60 * day],
                      "source": ["brave"] * 3, "kind": ["page"] * 3})
    it = pipeline.items(e)
    assert it.score_h[0] == pytest.approx(1.511, abs=0.001)
    assert it.long_h[0] == pytest.approx(1 + 2 * 0.5 ** (14 / 60) + 4 * 0.5 ** 1, abs=0.001)

def test_brave_redacts_and_deletes_its_copy(tmp_path):
    prof = tmp_path / "profile"; prof.mkdir()
    h = sqlite3.connect(prof / "History")
    h.executescript("""create table urls(id integer primary key, url text, title text);
        create table visits(id integer primary key, url int, visit_time int, transition int, visit_duration int);
        create table keyword_search_terms(url_id int, term text);""")
    h.execute("insert into urls values (1, ?, 'Welcome')", ["https://x.com/login?t=eyJ" + "a" * 30 + ".bbb"])
    h.execute("insert into visits values (1, 1, 13300000000000000, 0, 20000000)"); h.commit(); h.close()
    cfg = SimpleNamespace(profile=prof, raw=tmp_path / "raw", db=tmp_path / "t.duckdb")
    con = db.connect(cfg)
    assert adapters.brave(cfg, con)["new"] == 1
    url = con.execute("select url from brave_visits").fetchall()[0][0]
    assert "eyJ" not in url and "[secret]" in url
    assert list(cfg.raw.iterdir()) == []

def test_codex_imports_user_prompts_from_active_and_archived_sessions(tmp_path, monkeypatch, capsys):
    from tabtrail import cli

    codex_dir = tmp_path / "codex"
    monkeypatch.setenv("CODEX_HOME", str(codex_dir))
    monkeypatch.delenv("TABTRAIL_CODEX_DIR", raising=False)
    monkeypatch.setenv("TABTRAIL_HOME", str(tmp_path / "store"))
    monkeypatch.setenv("TABTRAIL_SOURCES", "codex")
    for setting in ("PROFILE", "CLAUDE_DIR", "PI_DIR"):
        monkeypatch.setenv(f"TABTRAIL_{setting}", str(tmp_path / setting.lower()))

    def rollout(directory, session, source, records):
        path = codex_dir / directory / f"rollout-{session}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {"type": "session_meta", "payload": {"id": session, "source": source}}
        path.write_text("".join(json.dumps(row) + "\n" for row in [metadata, *records]) + "{")

    def message(content, role="user"):
        return {"type": "response_item", "timestamp": "2026-01-01T00:00:00Z",
                "payload": {"type": "message", "role": role, "content": content}}

    def prompt(text):
        return {"type": "input_text", "text": text}

    user = message([prompt("Explain data retention for sk-abcdefghijklmnop1234"),
                    prompt("<environment_context>private settings</environment_context>")])
    active = [user, {"type": "event_msg", "payload": {"type": "user_message", "message": "duplicate"}},
              message([prompt("Assistant response")], role="assistant"),
              message([prompt("Injected developer setup")], role="developer"),
              message([{"type": "hook_prompt", "text": "Generated feedback"}])]
    rollout("sessions/2026/01/01", "active", "cli", active)
    rollout("archived_sessions", "active", "cli", active)
    rollout("archived_sessions", "archive", "vscode", [message([prompt("Index these Parquet data files")])])
    rollout("sessions", "worker", {"subagent": "review"}, [message([prompt("Review this code")])])

    cli.main(["--json", "run", "--to", "events"])
    first = json.loads(capsys.readouterr().out)
    assert first["ingest"]["codex"]["new"] == 2
    assert first["events"]["rows"] == 2
    cli.main(["--json", "run", "--to", "events"])
    assert json.loads(capsys.readouterr().out)["ingest"]["codex"]["new"] == 0
    cli.main(["--json", "last-run"])
    assert json.loads(capsys.readouterr().out)["sources_with_new_data"] == ["codex"]

    with db.connect(config.load(), read_only=True) as con:
        assert con.execute("select session_id, text from chat_messages order by session_id").fetchall() == [
            ("active", "Explain data retention for [secret]"), ("archive", "Index these Parquet data files")
        ]


def test_antigravity_only_imports_explicit_prompts_once(tmp_path):
    cfg = SimpleNamespace(antigravity_dir=tmp_path, db=tmp_path / "t.duckdb")
    logs = tmp_path / "session" / ".system_generated" / "logs"
    logs.mkdir(parents=True)
    user = dict(step_index=3, source="USER_EXPLICIT", type="USER_INPUT",
                created_at="2026-01-01T00:00:00Z", content=(
                    "<USER_REQUEST>Debug this sk-abcdefghijklmnop1234 key</USER_REQUEST>\n"
                    "<ADDITIONAL_METADATA>Do not import this</ADDITIONAL_METADATA>"))
    rows = [user, dict(user, step_index=4, source="MODEL"),
            dict(user, step_index=5, type="RUN_COMMAND"),
            dict(user, step_index=6, content="Plannotator Inbox: generated"),
            dict(user, step_index=7, created_at=None),
            dict(user, step_index=9, content="Explain the <USER_REQUEST> tag")]
    (logs / "transcript_full.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n{")
    (logs / "transcript.jsonl").write_text(json.dumps(dict(user, step_index=8)))
    con = db.connect(cfg)
    assert adapters.antigravity(cfg, con)["new"] == 2
    assert adapters.antigravity(cfg, con)["new"] == 0
    assert con.execute("select msg_id, source, text from chat_messages order by msg_id").fetchall() == [
        ("antigravity:session:3", "antigravity", "Debug this [secret] key"),
        ("antigravity:session:9", "antigravity", "Explain the <USER_REQUEST> tag")]
    assert not list(adapters.antigravity_transcripts(SimpleNamespace(antigravity_dir=tmp_path / "absent")))

    with (logs / "transcript_full.jsonl").open("a") as stream:
        stream.write("\n" + json.dumps(dict(user, content="Check the retry behavior")) + "\n")
    assert adapters.antigravity(cfg, con)["new"] == 1
    assert adapters.antigravity(cfg, con)["new"] == 0
    assert con.execute("select text from chat_messages where msg_id = 'antigravity:session:3:2'").fetchall() == [
        ("Check the retry behavior",)
    ]


def test_antigravity_imports_ide_cli_and_desktop_dirs(tmp_path, monkeypatch):
    ide_dir = tmp_path / "antigravity-ide" / "brain"
    cli_dir = tmp_path / "antigravity-cli" / "brain"
    desktop_dir = tmp_path / "antigravity" / "brain"
    for d, sess, text in [
        (ide_dir, "ide-sess", "How does DuckDB handle concurrent reads?"),
        (cli_dir, "cli-sess", "Compare agy CLI and Pi harness performance"),
        (desktop_dir, "desktop-sess", "Measure desktop agent response times"),
    ]:
        logs = d / sess / ".system_generated" / "logs"
        logs.mkdir(parents=True)
        row = dict(step_index=1, source="USER_EXPLICIT", type="USER_INPUT",
                   created_at="2026-01-02T00:00:00Z", content=f"<USER_REQUEST>{text}</USER_REQUEST>\n<ADDITIONAL_METADATA>x</ADDITIONAL_METADATA>")
        (logs / "transcript_full.jsonl").write_text(json.dumps(row) + "\n")

    cfg = SimpleNamespace(antigravity_dirs=(ide_dir, cli_dir, desktop_dir), db=tmp_path / "t.duckdb")
    con = db.connect(cfg)
    assert adapters.antigravity(cfg, con)["new"] == 3
    assert adapters.antigravity(cfg, con)["new"] == 0
    assert con.execute("select msg_id, text from chat_messages order by msg_id").fetchall() == [
        ("antigravity:cli-sess:1", "Compare agy CLI and Pi harness performance"),
        ("antigravity:desktop-sess:1", "Measure desktop agent response times"),
        ("antigravity:ide-sess:1", "How does DuckDB handle concurrent reads?"),
    ]

    monkeypatch.delenv("TABTRAIL_ANTIGRAVITY_DIR", raising=False)
    monkeypatch.setenv("TABTRAIL_HOME", str(tmp_path / "home"))
    default_cfg = config.load()
    names = [str(p) for p in default_cfg.antigravity_dirs]
    assert any(n.endswith(".gemini/antigravity-ide/brain") for n in names)
    assert any(n.endswith(".gemini/antigravity-cli/brain") for n in names)
    assert any(n.endswith(".gemini/antigravity/brain") for n in names)

    monkeypatch.setenv("TABTRAIL_ANTIGRAVITY_DIR", f"{ide_dir}{os.pathsep}{cli_dir}")
    custom_cfg = config.load()
    assert custom_cfg.antigravity_dirs == (ide_dir, cli_dir)


def test_steady_attention_is_steady(tmp_path):
    import time
    now, day = time.time(), 86400
    e = pd.DataFrame({"line": [f"x{i % 4}" for i in range(90)], "attention_s": [600.0] * 90, "ts": [now - i * day for i in range(90)],
                      "source": ["brave"] * 90, "kind": ["page"] * 90})
    it = pipeline.items(e)
    con = db.connect(SimpleNamespace(db=tmp_path / "t.duckdb"))
    emb = np.eye(4, dtype=np.float32)
    t = pipeline.topics(it, np.zeros(len(it), dtype=int), emb, con)
    assert t.trend_ratio[0] == pytest.approx(1.0, abs=0.05)

def test_dashboard_text_cannot_close_the_data_block():
    from tabtrail import dashboard
    page = dashboard._html({"topics": [{"words": "</script><script>alert(1)</script>"}]})
    data = page.split('type="application/json">')[1].split("</script>")[0]
    assert "<" not in data and json.loads(data)["topics"][0]["words"].startswith("</script>")

def _items(texts):
    n = len(texts)
    return pd.DataFrame({"text": texts, "first_ts": [0.0] * n, "attention_s": [60.0] * n, "score_h": [0.01] * n, "long_h": [0.01] * n, "events": [1] * n, "sources": ["brave"] * n})

def test_no_topics_writes_nothing(tmp_path):
    cfg = SimpleNamespace(db=tmp_path / "t.duckdb", profile_md=tmp_path / "profile.md")
    con = db.connect(cfg)
    items, emb = _items(["a b c"] * 3), np.eye(3, dtype=np.float32)
    cl = pipeline.clusters(emb)
    assert (cl == -1).all()
    t = pipeline.topics(items, cl, emb, con)
    assert t.empty and con.execute("select count(*) from topics").fetchall()[0][0] == 0
    pipeline.profile_md(t, items, cl, cfg)
    assert not cfg.profile_md.exists()

def test_only_the_latest_run_is_kept(tmp_path):
    con = db.connect(SimpleNamespace(db=tmp_path / "t.duckdb"))
    items = _items(["rust ownership borrow", "rust borrow checker", "duckdb sql window", "duckdb sql join"])
    emb = np.array([[1, 0], [1, 0.1], [0, 1], [0.1, 1]], dtype=np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    cl = np.array([0, 0, 1, 1])
    for _ in range(2): last = pipeline.topics(items, cl, emb, con).attrs["run_id"]
    for tab in pipeline.RUN_TABLES:
        assert con.execute(f"select distinct run_id from {tab}").fetchall() == [(last,)]


def test_negative_focus_duration_clamped_to_zero(tmp_path):
    cfg = SimpleNamespace(db=tmp_path / "t.duckdb", min_seconds=10)
    con = db.connect(cfg)
    con.execute(
        "INSERT INTO brave_visits VALUES (1, 1700000000, 'https://example.com/a', 'example.com', 'Graph engineering notes', 'link', 60.0, -36.0, NULL)"
    )
    ev = pipeline.events({}, cfg, con)
    assert len(ev) == 1
    assert ev.attention_s.iloc[0] == 0.0
