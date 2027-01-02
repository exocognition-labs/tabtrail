"""Command line. --json on any command prints JSON, so AI agents can run and read it."""
import argparse, json, sys, time
from . import config, db

STEPS = ["ingest", "events", "normalized", "items", "embeddings", "clusters", "topics", "profile_md"]

def build():
    from hamilton import driver
    from . import pipeline
    return driver.Builder().with_modules(pipeline).build()

def summarize(v):
    import numpy as np, pandas as pd
    if isinstance(v, pd.DataFrame): return {"rows": len(v), **({"llm_lines": v.attrs["llm_lines"]} if "llm_lines" in v.attrs else {}), **({"run_id": v.attrs["run_id"]} if "run_id" in v.attrs else {})}
    if isinstance(v, np.ndarray):
        if v.ndim == 1: return {"topics": int(len(set(v.tolist()) - {-1})), "no_topic_share": round(float((v < 0).mean()), 2) if len(v) else 0.0}
        return {"shape": list(v.shape)}
    return v

def run(cfg, to, sync_repo=None, no_sync=False):
    con = db.connect(cfg); dr = build()
    want = STEPS[: STEPS.index(to) + 1]
    t0 = time.time(); res = dr.execute(want, inputs={"cfg": cfg, "con": con}); con.close()
    out = {k: summarize(res[k]) for k in want}; out["seconds"] = round(time.time() - t0, 1)
    con = db.connect(cfg)
    run_id = out.get("topics", {}).get("run_id")   # same id as the topics it made; a new id when no topics were written
    con.execute("INSERT INTO runs VALUES (coalesce(?, nextval('run_seq')), ?, ?)", [run_id, int(time.time()), json.dumps(out, default=str)]); con.close()
    target = (sync_repo if sync_repo is not None else getattr(cfg, "sync_repo", "")).strip()
    if to == STEPS[-1] and target and not no_sync:
        from . import hub, snapshot
        try:
            out["sync"] = hub.sync(cfg, target, create=True)
        except snapshot.SnapshotError as error:
            out["sync"] = {"repo": target, "error": str(error)}
    return out

def main(argv=None):
    p = argparse.ArgumentParser(prog="tabtrail", description="Map your interests locally and publish private snapshots on demand.")
    p.add_argument("--json", action="store_true", help="print JSON (for scripts and AI agents)")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the pipeline: " + " -> ".join(STEPS))
    r.add_argument("--to", choices=STEPS, default=STEPS[-1], help="stop after this step")
    r.add_argument("--sync-repo", help="private Hugging Face dataset to auto-sync after a full run (overrides TABTRAIL_SYNC_REPO)")
    r.add_argument("--no-sync", action="store_true", help="skip automatic Hub sync even when TABTRAIL_SYNC_REPO is set")
    sub.add_parser("graph", help="list each step and the steps it needs")
    i = sub.add_parser("interests", help="interests from the latest run")
    i.add_argument("--mode", choices=["top", "recent", "rising", "fading"], default="top")
    i.add_argument("--source", choices=["brave", "claude", "pi", "codex", "antigravity"])
    i.add_argument("--limit", type=int, default=10)
    t = sub.add_parser("topic", help="one topic and its top items")
    t.add_argument("topic_id", type=int)
    t.add_argument("--limit", type=int, default=15)
    t.add_argument("--funes", action="store_true", help="include Funes session links and recall hints")
    t.add_argument("--memory", help="Funes memory name or path")
    t.add_argument("--resolve", action="store_true", help="resolve exact Funes turn sequence via `funes get`")
    m = sub.add_parser("match", help="which topic new text would join (nothing is saved)")
    m.add_argument("--kind", required=True, choices=["search", "page", "chat"]); m.add_argument("--text", required=True); m.add_argument("--mlx", action="store_true", help="summarize long chat text with the local model first")
    sub.add_parser("last-run", help="when the pipeline last ran, and whether it should run again")
    sub.add_parser("profile", help="print profile.md")
    sub.add_parser("status", help="what is stored")
    sub.add_parser("dashboard", help="write dashboard.html (all topics, scores and top items) and print its path")
    e = sub.add_parser("export", help="write a portable interest snapshot")
    e.add_argument("directory")
    e.add_argument("--label", action="append", default=[], metavar="TOPIC_ID=LABEL")
    s = sub.add_parser("snapshot", help="read a portable interest snapshot")
    source = s.add_mutually_exclusive_group(required=True)
    source.add_argument("directory", nargs="?")
    source.add_argument("--repo", help="read a previously downloaded dataset offline")
    s.add_argument("--topic", type=int)
    s.add_argument("--mode", choices=["top", "recent", "rising", "fading"], default="top")
    s.add_argument("--source", choices=["brave", "claude", "pi", "codex", "antigravity"])
    s.add_argument("--limit", type=int, default=10)
    publish = sub.add_parser("push", help="publish an approved snapshot to a private Hugging Face dataset")
    publish.add_argument("directory")
    publish.add_argument("--repo", required=True)
    publish.add_argument("--approve", required=True, metavar="SNAPSHOT_ID")
    publish.add_argument("--create", action="store_true", help="create the dataset privately if it does not exist")
    pull = sub.add_parser("pull", help="download a private interest snapshot for offline use")
    pull.add_argument("--repo", required=True)
    pull.add_argument("--revision", help="full Hub commit ID")
    sync = sub.add_parser("sync", help="publish unlabeled topic metrics from the latest completed run")
    sync.add_argument("--repo", required=True, help="dedicated private dataset for scheduled metrics")
    sync.add_argument("--create", action="store_true", help="create the dataset privately if it does not exist")
    a = p.parse_args(argv); cfg = config.load()
    if a.cmd == "run": out = run(cfg, a.to, sync_repo=a.sync_repo, no_sync=a.no_sync)
    elif a.cmd == "graph":
        dr = build()
        out = {v.name: sorted(v.required_dependencies) for v in dr.list_available_variables() if v.name in STEPS}
    elif a.cmd == "profile": print(cfg.profile_md.read_text()); return
    elif a.cmd in ("export", "snapshot", "push", "pull", "sync"):
        from . import hub, query, snapshot
        try:
            if a.cmd == "export":
                out = snapshot.export(cfg, a.directory, a.label)
            elif a.cmd == "snapshot":
                directory = hub.cached(cfg, a.repo) if a.repo else a.directory
                out = snapshot.show(directory, a.topic, a.mode, a.source, a.limit)
            elif a.cmd == "push":
                out = hub.push(cfg, a.repo, a.directory, a.approve, a.create)
            elif a.cmd == "pull":
                out = hub.pull(cfg, a.repo, a.revision)
            else:
                out = hub.sync(cfg, a.repo, a.create)
        except (snapshot.SnapshotError, query.Busy) as error:
            p.exit(1, f"{error}\n")
    else:
        from . import dashboard, query
        try:
            out = {"interests": lambda: query.interests(cfg, a.mode, a.source, a.limit),
                   "topic": lambda: query.topic(cfg, a.topic_id, a.limit, include_funes=a.funes or a.resolve or bool(a.memory), memory=a.memory, resolve=a.resolve),
                   "match": lambda: query.match(cfg, a.kind, a.text, a.mlx), "last-run": lambda: query.last_run(cfg),
                   "status": lambda: query.status(cfg), "dashboard": lambda: {"dashboard": dashboard.build(cfg)}}[a.cmd]()
        except query.Busy as e: out = {"error": str(e)}
    if a.json or a.cmd != "interests": print(json.dumps(out, indent=1, default=str))
    else:
        for r in out: print(f"{r['rank']:>4}. topic {r['topic_id']:<4} score {r['score']:>6}  trend {r['trend_ratio']:>5} {r['trend']:<7} {r['sources']:<16} {r['words']}")

if __name__ == "__main__": main()
