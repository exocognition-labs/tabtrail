"""Portable, versioned interest maps with an explicit export field list."""
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from . import adapters, query

TABLE = "topics.parquet"
MANIFEST = "manifest.json"
COLUMNS = {
    "topic_id": "INTEGER",
    "label": "VARCHAR",
    "rank": "BIGINT",
    "score": "DOUBLE",
    "trend_ratio": "DOUBLE",
    "trend": "VARCHAR",
    "items": "INTEGER",
    "events": "INTEGER",
    "attention_h": "DOUBLE",
    "sources": "VARCHAR",
}
VERSION = 1


class SnapshotError(ValueError):
    pass


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _valid_row(row):
    topic, label, rank, score, ratio, trend, items, events, hours, sources = row
    return (
        all(type(n) is int and n >= 0 for n in (topic, items, events))
        and type(rank) is int and rank > 0
        and all(type(n) is float and math.isfinite(n) and n >= 0 for n in (score, ratio, hours))
        and trend in {"rising", "steady", "fading"}
        and isinstance(label, str) and len(label) <= 120 and (not label or label.isprintable())
        and isinstance(sources, str) and set(sources.split(",")) <= adapters.ALL.keys()
    )


def write_table(path, rows):
    with duckdb.connect() as con:
        columns = ", ".join(f"{name} {type_}" for name, type_ in COLUMNS.items())
        con.execute(f"CREATE TABLE portable_topics ({columns})")
        placeholders = ", ".join("?" for _ in COLUMNS)
        con.executemany(f"INSERT INTO portable_topics VALUES ({placeholders})", rows)
        con.sql("SELECT * FROM portable_topics ORDER BY rank, topic_id").write_parquet(str(path))


def _labels(entries):
    labels = {}
    for entry in entries:
        key, sep, value = entry.partition("=")
        label = value.strip()
        if not sep or not re.fullmatch(r"[0-9]{1,10}", key) or not label or len(label) > 120 or not label.isprintable():
            raise SnapshotError("Use --label TOPIC_ID=LABEL with a printable label of 1 to 120 characters.")
        topic_id = int(key)
        if topic_id in labels:
            raise SnapshotError(f"Specify one label for topic {topic_id}.")
        labels[topic_id] = label
    return labels


def export(cfg, directory, label_entries=()):
    labels = _labels(label_entries)
    if not cfg.db.is_file():
        raise SnapshotError("No local run. Run tabtrail run first.")
    with query._con(cfg) as con:
        newest = con.execute(
            "SELECT max(t.run_id) FROM topics t JOIN runs r USING (run_id) "
            "WHERE json_extract(r.stats, '$.profile_md') IS NOT NULL"
        ).fetchall()[0][0]
        if newest is None:
            raise SnapshotError("No completed run with topics. Run tabtrail run first.")
        timestamp = con.execute("SELECT ts FROM runs WHERE run_id = ?", [newest]).fetchall()[0][0]
        local_rows = con.execute(
            f"SELECT topic_id, rank() OVER (ORDER BY score DESC), score, trend_ratio, {query.TREND}, "
            "items, events, attention_h, sources FROM topics WHERE run_id = ? ORDER BY score DESC, topic_id",
            [newest],
        ).fetchall()
    unknown = labels.keys() - {row[0] for row in local_rows}
    if unknown:
        raise SnapshotError(f"Topic IDs absent from this run: {sorted(unknown)}.")
    rows = [(topic_id, labels.get(topic_id, ""), *fields) for topic_id, *fields in local_rows]
    if not all(_valid_row(row) for row in rows):
        raise SnapshotError("The completed run contains invalid topic values.")
    directory = Path(directory)
    if directory.exists():
        raise SnapshotError("Choose a new export directory.")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as stage:
        output = Path(stage) / "snapshot"
        output.mkdir()
        write_table(output / TABLE, rows)
        metadata = {
            "version": VERSION,
            "generated_at": timestamp,
            "topic_count": len(rows),
            "table_sha256": _digest((output / TABLE).read_bytes()),
        }
        manifest = {**metadata, "snapshot_id": _digest(_json(metadata))}
        (output / MANIFEST).write_bytes(_json(manifest))
        output.rename(directory)
    return {**manifest, "directory": str(directory), "labels": labels}


def read(directory):
    directory = Path(directory)
    try:
        raw = (directory / MANIFEST).read_bytes()
        manifest = json.loads(raw)
        if not isinstance(manifest, dict):
            raise ValueError
        fields = {"version", "generated_at", "topic_count", "table_sha256"}
        if set(manifest) != fields | {"snapshot_id"}:
            raise ValueError
        metadata = {key: manifest[key] for key in fields}
        if (
            type(manifest["version"]) is not int or manifest["version"] != VERSION
            or type(manifest["generated_at"]) is not int or manifest["generated_at"] < 0
            or type(manifest["topic_count"]) is not int or manifest["topic_count"] <= 0
            or manifest["snapshot_id"] != _digest(_json(metadata))
            or manifest["table_sha256"] != _digest((directory / TABLE).read_bytes())
        ):
            raise ValueError
        datetime.fromtimestamp(manifest["generated_at"], tz=timezone.utc)
        with duckdb.connect() as con:
            relation = con.read_parquet(str(directory / TABLE))
            if relation.columns != list(COLUMNS) or list(map(str, relation.types)) != list(COLUMNS.values()):
                raise ValueError
            rows = relation.order("rank, topic_id").fetchall()
        if (
            len(rows) != manifest["topic_count"] or len({row[0] for row in rows}) != len(rows)
            or not all(_valid_row(row) for row in rows)
        ):
            raise ValueError
    except (OSError, ValueError, OverflowError, duckdb.Error):
        raise SnapshotError("Invalid or incompatible interest snapshot.") from None
    return manifest, rows


def show(directory, topic_id=None, mode="top", source=None, limit=10):
    manifest, rows = read(directory)
    manifest = {**manifest, "as_of": datetime.fromtimestamp(manifest["generated_at"], tz=timezone.utc).isoformat()}
    topics = [dict(zip(COLUMNS, row)) for row in rows]
    if topic_id is not None:
        topic = next((item for item in topics if item["topic_id"] == topic_id), None)
        if topic is None:
            raise SnapshotError(f"No topic {topic_id} in this snapshot.")
        return {"snapshot": manifest, "topic": topic}
    if mode == "recent":
        topics = [topic for topic in topics if topic["trend"] != "fading"]
    elif mode != "top":
        topics = [topic for topic in topics if topic["trend"] == mode]
    if source is not None:
        topics = [topic for topic in topics if source in topic["sources"].split(",")]
    return {"snapshot": manifest, "topics": topics[:limit]}
