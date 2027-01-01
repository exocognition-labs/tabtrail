"""Explicit publishing and pinned reads for private Hugging Face datasets."""
import json
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from . import adapters, snapshot

CARD = "README.md"
CARD_BYTES = b"---\ntags:\n- tabtrail\n---\n# TabTrail interest map\n\nA versioned snapshot of aggregate interest scores.\n"
METRICS_CARD = CARD_BYTES + b"\nThis dataset receives unlabeled snapshots from scheduled refreshes.\n"
REVISION = re.compile(r"[0-9a-f]{40}")
REPO = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")


def _repo(repo):
    if not REPO.fullmatch(repo) or any(part in {".", ".."} for part in repo.split("/")):
        raise snapshot.SnapshotError("Use a dataset name in the form OWNER/NAME.")
    return repo


def _client():
    try:
        from huggingface_hub import HfApi, get_token
    except ImportError:
        raise snapshot.SnapshotError("Install the TabTrail hub extra to access Hugging Face.") from None
    token = get_token()
    if not token:
        raise snapshot.SnapshotError("Sign in with hf auth login before accessing a private dataset.")
    return HfApi(endpoint="https://huggingface.co", token=token)


def _private(api, repo, revision=None):
    info = api.dataset_info(repo, revision=revision)
    if info.private is not True:
        raise snapshot.SnapshotError("TabTrail requires a private dataset.")
    if not isinstance(info.sha, str) or not REVISION.fullmatch(info.sha):
        raise snapshot.SnapshotError("The Hub did not return a pinned dataset revision.")
    return info


def _download(api, repo, name, revision):
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, name, repo_type="dataset", revision=revision,
                                token=api.token, endpoint=api.endpoint))


def _scan(rows, directory):
    labels = "\n".join(row[1] for row in rows if row[1])
    if not labels:
        return
    if adapters.SECRET.search(labels):
        raise snapshot.SnapshotError("A topic label contains a possible secret. Upload stopped.")
    text = directory / "labels.txt"
    text.write_text(labels, encoding="utf-8")
    try:
        result = subprocess.run(
            ["trufflehog", "filesystem", "--no-verification", "--no-update", "--no-ignore-tag",
             "--fail", "--fail-on-scan-errors", str(text)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        raise snapshot.SnapshotError("The secret scanner is unavailable. Upload stopped.") from None
    if result.returncode:
        raise snapshot.SnapshotError("The secret scanner reported a finding or an error. Upload stopped.")


def _cache(cfg, repo):
    return cfg.home / "hub" / repo


def _record(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        try:
            temp.write(snapshot._json(data))
            temp.close()
            Path(temp.name).replace(path)
        finally:
            Path(temp.name).unlink(missing_ok=True)


def _publish(api, repo, staged, manifest, create, card):
    from huggingface_hub import CommitOperationAdd
    from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError
    from httpx import TransportError

    try:
        _private(api, repo)
    except RepositoryNotFoundError:
        if not create:
            raise snapshot.SnapshotError("Dataset not found or inaccessible. Use --create for a new private dataset.") from None
        api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    previous = None
    for _ in range(3):
        head = _private(api, repo)
        files = {file.rfilename for file in head.siblings or ()}
        if snapshot.MANIFEST in files:
            if CARD not in files or _download(api, repo, CARD, head.sha).read_bytes() != card:
                raise snapshot.SnapshotError("Choose a dataset for this publishing mode. The destination has a different dataset card.")
            remote = _download(api, repo, snapshot.MANIFEST, head.sha).read_bytes()
            if remote == snapshot._json(manifest) and {snapshot.TABLE, CARD} <= files:
                table = _download(api, repo, snapshot.TABLE, head.sha)
                if snapshot._digest(table.read_bytes()) == manifest["table_sha256"]:
                    return head.sha, False
        elif files - {".gitattributes"}:
            raise snapshot.SnapshotError("Use an empty dataset or an existing TabTrail dataset.")
        if previous is not None and head.sha != previous:
            raise snapshot.SnapshotError("Dataset changed during upload. Review the latest revision before retrying.")
        previous = head.sha
        operations = [
            CommitOperationAdd(path_in_repo=name, path_or_fileobj=(staged / name).read_bytes())
            for name in (snapshot.MANIFEST, snapshot.TABLE, CARD)
        ]
        try:
            commit = api.create_commit(repo, operations, repo_type="dataset", revision="main",
                                       parent_commit=head.sha, commit_message="Publish TabTrail interest snapshot")
            if not REVISION.fullmatch(commit.oid):
                raise snapshot.SnapshotError("The Hub did not confirm the commit revision.")
            return commit.oid, True
        except HfHubHTTPError as error:
            if error.response.status_code not in {409, 412, 429, 500, 502, 503, 504}:
                raise
        except TransportError:
            pass
    raise snapshot.SnapshotError("Upload could not be confirmed. Check the dataset before retrying.")


def push(cfg, repo, directory, approval, create=False):
    return _push(cfg, repo, directory, approval, create, CARD_BYTES)


def _push(cfg, repo, directory, approval, create, card):
    repo = _repo(repo)
    manifest, rows = snapshot.read(directory)
    if approval != manifest["snapshot_id"]:
        raise snapshot.SnapshotError("Approve the exact snapshot ID shown by tabtrail export.")
    with TemporaryDirectory() as stage:
        staged = Path(stage)
        _scan(rows, staged)
        # Re-encode only the allowed fields. Extra Parquet metadata cannot ride along.
        snapshot.write_table(staged / snapshot.TABLE, rows)
        if snapshot._digest((staged / snapshot.TABLE).read_bytes()) != manifest["table_sha256"]:
            raise snapshot.SnapshotError("Snapshot encoding differs. Export a fresh snapshot before publishing.")
        (staged / snapshot.MANIFEST).write_bytes(snapshot._json(manifest))
        (staged / CARD).write_bytes(card)
        api = _client()
        from huggingface_hub.errors import HfHubHTTPError
        from httpx import TransportError

        try:
            revision, changed = _publish(api, repo, staged, manifest, create, card)
        except (HfHubHTTPError, TransportError, OSError):
            raise snapshot.SnapshotError("Could not publish to the private dataset. Check access and connectivity.") from None
    receipt = {"repo": repo, "revision": revision, "snapshot_id": approval}
    _record(_cache(cfg, repo) / "published.json", receipt)
    return {**receipt, "changed": changed}


def sync(cfg, repo, create=False):
    """Publish the latest completed run without any labels, for unattended jobs."""
    _repo(repo)
    with TemporaryDirectory() as temporary:
        directory = Path(temporary) / "snapshot"
        manifest = snapshot.export(cfg, directory)
        return _push(cfg, repo, directory, manifest["snapshot_id"], create, METRICS_CARD)


def pull(cfg, repo, revision=None):
    repo = _repo(repo)
    if revision is not None and not REVISION.fullmatch(revision):
        raise snapshot.SnapshotError("Use the full commit ID when selecting a revision.")
    api = _client()
    from huggingface_hub.errors import HfHubHTTPError
    from httpx import TransportError

    cache = _cache(cfg, repo)
    cache.mkdir(parents=True, exist_ok=True)
    try:
        pinned = _private(api, repo, revision).sha
        with TemporaryDirectory(dir=cache) as temporary:
            stage = Path(temporary) / "snapshot"
            stage.mkdir()
            for name in (snapshot.MANIFEST, snapshot.TABLE):
                shutil.copyfile(_download(api, repo, name, pinned), stage / name)
            manifest, _ = snapshot.read(stage)
            destination = cache / pinned
            try:
                stage.rename(destination)
            except OSError:
                # Concurrent downloads can both validate the same immutable revision.
                if snapshot.read(destination)[0] != manifest:
                    raise snapshot.SnapshotError("The cached revision differs from the validated snapshot.") from None
    except (HfHubHTTPError, TransportError, OSError):
        raise snapshot.SnapshotError("Could not download the private snapshot. The previous cache is still available.") from None
    receipt = {"repo": repo, "revision": pinned, "snapshot_id": manifest["snapshot_id"]}
    _record(cache / "current.json", receipt)
    return {**receipt, "directory": str(destination)}


def cached(cfg, repo):
    cache = _cache(cfg, _repo(repo))
    try:
        receipt = json.loads((cache / "current.json").read_bytes())
        revision = receipt["revision"]
        if not REVISION.fullmatch(revision):
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError):
        raise snapshot.SnapshotError("No cached snapshot. Run tabtrail pull first.") from None
    return cache / revision
