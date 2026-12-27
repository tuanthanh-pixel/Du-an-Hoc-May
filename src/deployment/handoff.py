"""Pack a committed Canh Rừng snapshot for private transfer, or check an extracted copy."""
import argparse
import csv
import hashlib
import io
import json
import subprocess
import tempfile
import zipfile
from pathlib import Path

from src.deployment.build_site import INPUT_HASH, RESULT_HASH
from src.paths import BETA_WEIGHTS, ROOT, RUNS

OUTPUT = RUNS / "e16/CanhRung-E16.zip"
MANIFEST = "E16-manifest.json"
TRACKED = ("README.md", "data.yaml", "configs", "src", "tests", "functions", "requirements",
           "requirements.txt", "docs", "reports", ".gitignore", ".gitattributes")
CLIPS = ("video_002", "video_016", "video_017")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, expected):
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f"SHA-256 mismatch: {path.name}")
    return data


def private_files():
    """Only include the frozen E11c inputs/results and three identified E10 clips."""
    source = RUNS / "e11c"
    inputs = checked(source / "E11c_inputs.zip", INPUT_HASH)
    yield "runs/e11c/E11c_inputs.zip", inputs
    yield "runs/e11c/E11c_results.zip", checked(source / "E11c_results.zip", RESULT_HASH)
    lock = json.loads((ROOT / "reports/e8/locked.json").read_text(encoding="utf-8"))
    weights = checked(BETA_WEIGHTS, lock["checkpoints"]["beta"])
    with zipfile.ZipFile(io.BytesIO(inputs)) as z:
        if z.read("best.pt") != weights:
            raise ValueError("E11c and E8 weights differ")
        yield BETA_WEIGHTS.relative_to(ROOT).as_posix(), weights
        for key in ("e7b", "e8"):
            config = ROOT / "reports" / key / "demo.json"
            if json.loads(z.read(key + ".json")) != json.loads(config.read_text(encoding="utf-8")):
                raise ValueError(f"Unexpected {key} configuration")
        demos = [r["image"] for r in json.loads(z.read("manifest.json"))["images"] if r["reason"] == "demo"]
        if len(set(demos)) != 4:
            raise ValueError("Expected four validation samples")
        for name in demos:
            yield "runs/e16/samples/" + name, z.read("images/" + name)
    with (ROOT / "reports/video/e10/clips_review.csv").open(encoding="utf-8-sig", newline="") as stream:
        clips = {row["clip"]: row for row in csv.DictReader(stream)}
    for clip in CLIPS:
        row = clips[clip]
        path = RUNS / "e10/ready20/videos" / row["kind"] / row["file"]
        yield f"runs/e16/samples/{clip}.mp4", checked(path, row["sha256"])


def verify(root):
    """Verify listed files without unpickling weights or loading the detector."""
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    files = manifest["sha256"]
    if not files:
        raise ValueError("Empty manifest")
    base = root.resolve()
    for name, expected in files.items():
        path = (root / name).resolve()
        if not path.is_relative_to(base):
            raise ValueError("Path outside the package")
        checked(path, expected)
    print(f"Verified {len(files)} files at {manifest['commit']}")


def build():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    checksum = OUTPUT.with_suffix(".zip.sha256")
    if OUTPUT.exists() or checksum.exists():
        raise FileExistsError(f"Archive the previous package first: {OUTPUT}")
    if git("status", "--porcelain", "--", *TRACKED):
        raise ValueError("Commit the files to be packaged first")
    revision = git("rev-parse", "HEAD").decode().strip()
    snapshot = git("archive", "--format=zip", revision, "--", *TRACKED)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUTPUT.parent) as work:
        package = Path(work) / OUTPUT.name
        with zipfile.ZipFile(io.BytesIO(snapshot)) as src, zipfile.ZipFile(package, "x") as out:
            hashes = {}
            for entry in src.infolist():
                if not entry.is_dir():
                    data = src.read(entry)
                    hashes[entry.filename] = digest(data)
                    out.writestr(entry.filename, data, compress_type=zipfile.ZIP_DEFLATED)
            for name, data in private_files():
                if name in hashes:
                    raise ValueError(f"Duplicate package member: {name}")
                hashes[name] = digest(data)
                out.writestr(name, data)
            manifest = {"commit": revision, "sha256": hashes}
            out.writestr(MANIFEST, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        with zipfile.ZipFile(package) as archive:
            if archive.testzip() is not None:
                raise ValueError("Damaged ZIP")
        with package.open("rb") as stream:
            sha = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                sha.update(chunk)
        package.rename(OUTPUT)
        checksum.write_text(f"{sha.hexdigest()}  {OUTPUT.name}\n", encoding="utf-8")
    print(f"{OUTPUT}\n{checksum}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Check the extracted package in this project")
    if parser.parse_args().verify:
        verify(ROOT)
    else:
        build()


if __name__ == "__main__":
    main()
