"""Version live source code and authenticate read-only published evidence."""

import hashlib
import json
import tomllib
from functools import cache
from pathlib import Path


@cache
def _renamed_sources():
    with Path(__file__).with_name("source_versions.toml").open("rb") as stream:
        return tomllib.load(stream)


def recorded_digest(name, digest):
    pair = _renamed_sources().get(name)
    if pair and digest == pair["renamed"]:
        return pair["recorded"]
    return digest


def source_digest(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return recorded_digest(f"{path.parent.name}/{path.name}", digest)


@cache
def publication():
    raw = Path(__file__).with_name("published_sources.toml").read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "00146c4d778c6a13ca0def58043a18fafa4c42da0f607a8fb961c7c0436b7780"
    ):
        raise ValueError("Published source manifest checksum mismatch")
    return tomllib.loads(raw.decode())


def verify_published(work, series):
    """Authenticate an extracted publication before reading its recorded trials."""
    spec = publication()[series]
    tree = hashlib.sha256()
    for path in sorted(work.rglob("*"), key=lambda p: p.relative_to(work).as_posix()):
        rel = path.relative_to(work)
        if path.is_symlink():
            raise ValueError("Unexpected symlink in the published evidence")
        # Documented destination for derived reports in a read-only replay.
        if rel.parts[0] == "report" or path.is_dir():
            continue
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        tree.update(f"{digest}  {rel.as_posix()}\n".encode())
    if tree.hexdigest() != spec["tree_sha256"]:
        raise ValueError(f"{series} evidence differs from the published archive")
    frozen = json.loads((work / "frozen.json").read_bytes())
    for field in ("version",) if series == "initial" else ("code", "sources"):
        if frozen[field] != spec[field]:
            raise ValueError(
                f"Frozen {field} differs from the published source revision"
            )
    return spec
