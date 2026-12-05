"""Recognize byte-exact source snapshots from before the package rename."""

import hashlib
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
