# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Apply and verify the GLM-5.3 patches against the pinned SGLang v0.5.17 archive."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PATCHES = ROOT / "dockerfile/patches/base"
ARCHIVE_SHA256 = "cda04fa0b97bba5633be6f70ddcaf4da1de16bc8d7a7e8ef34ad6465d8f10db7"


def digest(path):
    """Return the SHA-256 hex digest of a file."""
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def prepare(archive, output):
    """Unpack the pinned SGLang archive and apply and verify each patch."""
    if ROOT in output.resolve().parents:
        raise ValueError("Choose an output directory outside the plugin checkout")
    if digest(archive) != ARCHIVE_SHA256:
        raise ValueError("Expected the pinned SGLang v0.5.17 git archive")
    manifest = json.loads((PATCHES / "postcondition.json").read_text())
    layers = sorted(PATCHES.glob("*.patch"))
    if len(layers) != 21 or [p.stem for p in layers] != sorted(manifest):
        raise ValueError("Incomplete GLM-5.3 patch series")
    output.mkdir()
    engine = output / "sglang"
    engine.mkdir()
    subprocess.run(["tar", "--strip-components=1", "-xzf", archive, "-C", engine], check=True)
    for patch in layers:
        subprocess.run(["git", "apply", "-p1", patch], cwd=engine, check=True)
        for name, expected in manifest[patch.stem].items():
            if digest(engine / name) != expected:
                raise ValueError(f"{patch.stem}: checksum mismatch for {name}")
    print(f"Verified {len(layers)} patches, {sum(map(len, manifest.values()))} checksums")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Pinned v0.5.17 source archive")
    parser.add_argument("output", type=Path, help="New directory outside existing Git trees")
    args = parser.parse_args()
    prepare(args.archive, args.output)
