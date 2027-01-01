"""Map TabTrail topic provenance events to Funes session pointers and exact turns."""
import hashlib
import math
import pathlib
import re
import subprocess
import time

HEADER_RE = re.compile(r"^\[([^\]]+)\]\s+user\s+seq(\d+)\s+turn=(\S+)$")
FOOTER_RE = re.compile(r"^turns\s+(\d+)-(\d+)\s+of\s+(\d+)$")
BROWSER_SOURCES = frozenset({"brave"})

DEFAULT_PAGE_SIZE = 200
DEFAULT_MAX_SESSIONS = 8
DEFAULT_MAX_PAGES_PER_SESSION = 5
DEFAULT_MAX_CALLS = 40
MAX_LINKS_PER_ITEM = 12
LOOKUP_SECONDS = 30


def _is_missing(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return False


def split_location(location: str | None) -> tuple[str | None, int | None]:
    """Split a TabTrail location like '/path/session.jsonl#L12' into (path, line)."""
    if not isinstance(location, str) or not location:
        return None, None
    if "#L" in location:
        path_part, line_part = location.rsplit("#L", 1)
        if line_part.isdigit():
            return path_part or None, int(line_part)
    return location, None


def get_argv(session_id: str, *, memory: str | None = None, seq: int | None = None,
             end: int | None = None,
             funes_bin: str = "funes") -> list[str]:
    """Build a shell-free argv list for `funes get`."""
    argv = [funes_bin, "get"]
    if seq is not None:
        argv.extend(["--from", str(seq), "--to", str(seq if end is None else end)])
    if memory:
        argv.extend(["--memory", memory])
    return [*argv, "--", session_id]


def recall_argv(query_text: str, *, memory: str | None = None, funes_bin: str = "funes") -> list[str]:
    """Build a shell-free argv list for `funes recall`."""
    argv = [funes_bin, "recall"]
    if memory:
        argv.extend(["--memory", memory])
    return [*argv, "--", query_text]


def _claude_ids(msg_id: str | None, session_id: str | None, location: str | None) -> tuple[str | None, str | None]:
    path_str, line_num = split_location(location)
    stem = pathlib.Path(path_str).stem if path_str else None
    funes_session = stem or (session_id if isinstance(session_id, str) and session_id else None)
    if not funes_session:
        return None, None
    if not isinstance(msg_id, str) or not msg_id:
        return funes_session, None
    if ":" in msg_id:
        return funes_session, None
    if line_num is not None and msg_id == f"{funes_session}:{line_num}":
        return funes_session, None
    return funes_session, msg_id


def _pi_ids(msg_id: str | None, location: str | None) -> tuple[str | None, str | None]:
    path_str, line_num = split_location(location)
    if not path_str:
        return None, None
    funes_session = pathlib.Path(path_str).stem
    if not funes_session:
        return None, None
    if not isinstance(msg_id, str) or not msg_id.startswith("pi:"):
        return funes_session, None
    raw_id = msg_id[3:]
    if not raw_id or ":" in raw_id:
        return funes_session, None
    if line_num is not None:
        fallback = hashlib.sha1(f"{path_str}:{line_num}".encode()).hexdigest()[:16]
        if raw_id == fallback:
            return funes_session, None
    return funes_session, raw_id


def event_link(source: str | None, msg_id: str | None, session_id: str | None,
               ts, location: str | None, *, memory: str | None = None) -> dict | None:
    """Convert one Claude or Pi provenance event into a Funes session pointer dict."""
    if _is_missing(source):
        return None
    msg_val = None if _is_missing(msg_id) else str(msg_id)
    sess_val = None if _is_missing(session_id) else str(session_id)
    loc_val = None if _is_missing(location) else str(location)

    if source == "claude":
        funes_session, turn_uuid = _claude_ids(msg_val, sess_val, loc_val)
    elif source == "pi":
        funes_session, turn_uuid = _pi_ids(msg_val, loc_val)
    else:
        return None

    if not funes_session:
        return None

    get_ptr: dict = {"session_id": funes_session, "argv": get_argv(funes_session, memory=memory)}
    if memory:
        get_ptr["memory"] = memory

    return {
        "source": source,
        "session_id": funes_session,
        "turn_uuid": turn_uuid,
        "ts": None if _is_missing(ts) else int(ts),
        "location": loc_val,
        "get": get_ptr,
        "resolution": "session_only" if turn_uuid else "fallback_id",
    }


def parse_user_turn_seqs(output: str) -> tuple[dict[str, list[int]], tuple[int, int, int] | None]:
    """Parse candidate `[ts] user seqN turn=UUID` headers and optional footer from `funes get` output."""
    turns: dict[str, list[int]] = {}
    footer: tuple[int, int, int] | None = None
    expect_header = True
    for line in output.splitlines():
        if expect_header:
            match = HEADER_RE.match(line)
            if match:
                seq = int(match.group(2))
                turn_uuid = match.group(3)
                seqs = turns.setdefault(turn_uuid, [])
                if seq not in seqs:
                    seqs.append(seq)
            else:
                fmatch = FOOTER_RE.match(line)
                if fmatch:
                    footer = (int(fmatch.group(1)), int(fmatch.group(2)), int(fmatch.group(3)))
            expect_header = False
        elif line == "---":
            expect_header = True
        else:
            fmatch = FOOTER_RE.match(line)
            if fmatch:
                footer = (int(fmatch.group(1)), int(fmatch.group(2)), int(fmatch.group(3)))
    return turns, footer


def verify_turn_seq(session_id: str, seq: int, expected_uuid: str, *,
                    memory: str | None = None, funes_bin: str = "funes",
                    deadline: float, budget: list[int]) -> str:
    """Verify `(session_id, seq)` via `funes get --from N --to N` and check the first rendered header."""
    timeout = deadline - time.monotonic()
    if budget[0] <= 0 or timeout <= 0:
        return "budget_exceeded"
    budget[0] -= 1
    argv = get_argv(session_id, memory=memory, seq=seq, funes_bin=funes_bin)
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, check=False, timeout=timeout)
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return "unavailable"
    if proc.returncode != 0:
        return "missing_turn"
    lines = proc.stdout.splitlines()
    if not lines:
        return "missing_turn"
    match = HEADER_RE.match(lines[0])
    if match and int(match.group(2)) == seq and match.group(3) == expected_uuid:
        return "exact"
    return "missing_turn"


def resolve_session_turns(session_id: str, *, memory: str | None = None,
                          funes_bin: str = "funes", page_size: int = DEFAULT_PAGE_SIZE,
                          max_pages: int = DEFAULT_MAX_PAGES_PER_SESSION,
                          deadline: float, budget: list[int]) -> tuple[str, dict[str, list[int]]]:
    """Query `funes get` without a shell under a bounded page/call budget and collect candidate turn seqs."""
    turns: dict[str, list[int]] = {}
    start = 0
    for _ in range(max_pages):
        timeout = deadline - time.monotonic()
        if budget[0] <= 0 or timeout <= 0:
            return ("ok", turns) if turns else ("budget_exceeded", {})
        budget[0] -= 1
        argv = get_argv(session_id, memory=memory, seq=start, end=start + page_size - 1, funes_bin=funes_bin)
        try:
            proc = subprocess.run(argv, capture_output=True, text=True, check=False, timeout=timeout)
        except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
            return "unavailable", {}
        if proc.returncode != 0:
            return ("ok", turns) if turns else ("missing_session", {})
        page_turns, footer = parse_user_turn_seqs(proc.stdout)
        for uid, seqs in page_turns.items():
            bucket = turns.setdefault(uid, [])
            for seq in seqs:
                if seq not in bucket:
                    bucket.append(seq)
        if not footer:
            break
        _, end, total = footer
        if end + 1 >= total or end < start:
            break
        start = end + 1
    return "ok", turns


def related_recall(words: str, *, memory: str | None = None, reason: str = "browser_only") -> dict | None:
    """Offer a Funes recall pointer using topic words."""
    query_text = " ".join((words or "").split())
    if not query_text:
        return None
    out: dict = {
        "reason": reason,
        "query": query_text,
        "argv": recall_argv(query_text, memory=memory),
    }
    if memory:
        out["memory"] = memory
    return out


def attach_topic_evidence(topic_data: dict, events_rows: list[dict], *,
                          memory: str | None = None, resolve: bool = False,
                          funes_bin: str = "funes",
                          max_sessions: int = DEFAULT_MAX_SESSIONS,
                          max_pages_per_session: int = DEFAULT_MAX_PAGES_PER_SESSION,
                          max_calls: int = DEFAULT_MAX_CALLS) -> dict:
    """Attach structured Funes links per top item and recall hint to a topic dict."""
    by_text: dict[str, list[dict]] = {}
    for row in events_rows:
        text = row.get("text")
        if text is None:
            continue
        by_text.setdefault(text, []).append(row)

    session_cache: dict[str, tuple[str, dict[str, list[int]]]] = {}
    verified_cache: dict[tuple[str, int, str], str] = {}
    budget = [max_calls]
    deadline = time.monotonic() + LOOKUP_SECONDS
    linked_items = 0
    total_links = 0
    exact_links = 0

    for item in topic_data.get("top_items", []):
        seen: set[tuple] = set()
        links: list[dict] = []
        for row in by_text.get(item.get("text"), []):
            link = event_link(
                row.get("source"),
                row.get("msg_id"),
                row.get("session_id"),
                row.get("ts"),
                row.get("location"),
                memory=memory,
            )
            if link is None:
                continue
            key = (link["source"], link["session_id"], link["turn_uuid"], link["location"])
            if key in seen:
                continue
            seen.add(key)
            links.append(link)

        links.sort(key=lambda x: (-(x["ts"] if x["ts"] is not None else -1), x["source"], x["session_id"],
                                  x["location"] or "", x["turn_uuid"] or ""))
        if len(links) > MAX_LINKS_PER_ITEM:
            item["funes_omitted"] = len(links) - MAX_LINKS_PER_ITEM
            links = links[:MAX_LINKS_PER_ITEM]

        if resolve:
            for link in links:
                turn_uuid = link["turn_uuid"]
                if not turn_uuid:
                    continue
                sess = link["session_id"]
                if sess not in session_cache:
                    if len(session_cache) >= max_sessions or budget[0] <= 0:
                        link["resolution"] = "budget_exceeded"
                        continue
                    session_cache[sess] = resolve_session_turns(
                        sess,
                        memory=memory,
                        funes_bin=funes_bin,
                        max_pages=max_pages_per_session,
                        deadline=deadline,
                        budget=budget,
                    )
                status, mapping = session_cache[sess]
                if status != "ok":
                    link["resolution"] = status
                    continue
                candidates = mapping.get(turn_uuid, [])
                if not candidates:
                    link["resolution"] = "missing_turn"
                    continue
                final_status = "missing_turn"
                for cand_seq in candidates:
                    vkey = (sess, cand_seq, turn_uuid)
                    if vkey not in verified_cache:
                        verified_cache[vkey] = verify_turn_seq(
                            sess,
                            cand_seq,
                            turn_uuid,
                            memory=memory,
                            funes_bin=funes_bin,
                            deadline=deadline,
                            budget=budget,
                        )
                    vstatus = verified_cache[vkey]
                    if vstatus == "exact":
                        link["get"]["seq"] = cand_seq
                        link["get"]["from"] = cand_seq
                        link["get"]["to"] = cand_seq
                        link["get"]["argv"] = get_argv(sess, memory=memory, seq=cand_seq)
                        final_status = "exact"
                        exact_links += 1
                        break
                    if vstatus in ("budget_exceeded", "unavailable"):
                        final_status = vstatus
                        break
                link["resolution"] = final_status

        item["funes"] = links
        if links:
            linked_items += 1
            total_links += len(links)

    sources = {s.strip() for s in str(topic_data.get("sources", "")).split(",") if s.strip()}
    is_browser_only = bool(sources) and sources <= BROWSER_SOURCES
    recall = None
    if total_links == 0:
        recall = related_recall(
            topic_data.get("words", ""),
            memory=memory,
            reason="browser_only" if is_browser_only else "no_links",
        )
    elif resolve and exact_links == 0:
        recall = related_recall(
            topic_data.get("words", ""),
            memory=memory,
            reason="no_resolved_links",
        )

    topic_data["funes"] = {
        "memory": memory,
        "resolve": bool(resolve),
        "linked_items": linked_items,
        "links": total_links,
        "exact_links": exact_links,
        "related_recall": recall,
    }
    return topic_data
