"""Build and independently verify both participant archives. No server state is read."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "kit"
COMMON = ("check_ground.py", "interface.json", "feature-fixture.json", "requirements.txt",
          "setup.sh", "export_onnx.sh", "test_submission.sh", "FAQ.md")
GUIDE = "G1-Round-2-Temple-Finalist-Handoff-EN.pdf"


def members(round_id):
    if round_id not in ("R1", "R2"):
        raise ValueError("Unknown round")
    lock = json.loads((ROOT / "asset-lock.json").read_bytes())
    source = {name: KIT / name for name in COMMON}
    source["runner.py"] = KIT / ("runner-R1.py" if round_id == "R1" else "runner.py")
    for filename in ("practice.json", "submission.json", "README.md"):
        path = Path(filename)
        source[filename] = KIT / (filename if round_id == "R1" else f"{path.stem}-R2{path.suffix}")
    if round_id == "R2":
        source["try_examples.sh"] = KIT / "try_examples.sh"
    ref = f"reference-{round_id}.json"
    source[ref] = KIT / ref
    for name, path in source.items():
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or linked kit member: {name}")
        yield name, path.read_bytes()
    assets = ROOT / "assets" / "unitree"
    for rel, spec in sorted(lock["unitree"]["assets"].items()):
        path = assets / rel
        if not path.resolve().is_relative_to(assets.resolve()) or path.is_symlink():
            raise ValueError(f"Invalid asset: {rel}")
        data = path.read_bytes()
        if len(data) != spec["bytes"] or hashlib.sha256(data).hexdigest() != spec["sha256"]:
            raise ValueError(f"Asset integrity mismatch: {rel}")
        yield "assets/unitree/" + rel, data
    yield "asset-lock.json", json.dumps({k: lock[k] for k in ("unitree", "mujoco")}, indent=2).encode()


def verify(path, round_id):
    with zipfile.ZipFile(path) as z:
        names = set()
        for name, data in members(round_id):
            if z.read(name) != data:
                raise ValueError(f"{round_id} content mismatch for {name}")
            names.add(name)
        if names != set(z.namelist()) or len(z.namelist()) != len(names):
            raise ValueError("Unexpected or duplicate archive entries")
        if json.loads(z.read("practice.json"))["round"] != round_id:
            raise ValueError("Wrong practice round")
        spec = json.loads(z.read("submission.json"))
        required = {"source", "policy"} | ({"report"} if round_id == "R2" else set())
        if {x["id"] for x in spec["slots"] if x["required"]} != required:
            raise ValueError("Wrong submission contract")


def build(path, round_id):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / "kit.zip"
        with zipfile.ZipFile(pending, "w") as z:
            for name, data in members(round_id):
                info = zipfile.ZipInfo(name, (2026, 12, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = (0o100755 if name.endswith(".sh") else 0o100644) << 16
                z.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
        verify(pending, round_id)
        os.replace(pending, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=ROOT / "build/starter-kit.zip")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for rid, suffix in [("R1", ""), ("R2", "-R2")]:
        path = args.output.with_name(args.output.stem + suffix + ".zip")
        if args.verify:
            verify(path, rid)
        else:
            build(path, rid)
        print(rid, path, "OK")
    guide = ROOT / "docs/round-2-handoff.pdf"
    copy = args.output.parent / GUIDE
    if args.verify:
        if copy.read_bytes() != guide.read_bytes():
            raise ValueError("Wrong Round 2 guide")
    else:
        copy.write_bytes(guide.read_bytes())


if __name__ == "__main__":
    main()
