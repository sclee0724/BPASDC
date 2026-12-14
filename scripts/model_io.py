"""Validate and restore the exact selected artifacts listed in the release manifest."""

from hashlib import sha256
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "models/model_manifest.json"


def digest(path):
    result = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            result.update(chunk)
    return result.hexdigest()


def read_manifest():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def model_path(root, name):
    relative = PurePosixPath(name)
    if not relative.parts or relative.is_absolute() or PureWindowsPath(name).drive or ".." in relative.parts or "\\" in name:
        raise ValueError(f"Invalid artifact path: {name}")
    return Path(root).joinpath(*relative.parts)


def verify(root, manifest):
    for record in manifest["files"]:
        path = model_path(root, record["path"])
        if not path.is_file() or path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
            raise ValueError(f"Missing or different model artifact: {path}")
    return len(manifest["files"])


def restore_archive(source, output, manifest, archive_group=None):
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    selected = [record for record in manifest["files"]
                if archive_group is None or record.get("archive_group", "selected") == archive_group]
    if not selected:
        raise ValueError(f"No artifacts listed for archive group: {archive_group}")
    with ZipFile(source) as archive:
        for record in selected:
            path = model_path(output, record["path"])
            if path.is_file() and path.stat().st_size == record["bytes"] and digest(path) == record["sha256"]:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".partial")
            result = sha256()
            try:
                with archive.open(record["source_archive_path"]) as handle, temporary.open("wb") as target:
                    for chunk in iter(lambda: handle.read(4 * 1024**2), b""):
                        target.write(chunk)
                        result.update(chunk)
                if temporary.stat().st_size != record["bytes"] or result.hexdigest() != record["sha256"]:
                    raise ValueError(f"Collected archive does not match the release artifact: {record['path']}")
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
    (output / "model_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return verify(output, {"files": selected})
