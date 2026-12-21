#!/usr/bin/env bash
# Optional Temple practice. Run exactly two public cases, one at a time for separate videos.
set -euo pipefail
unset PYTHONPATH
if [[ $# -ne 1 || ! -f "$1" ]]; then
    echo 'Usage: bash try_examples.sh /path/to/model.onnx' >&2
    exit 2
fi
model=$(realpath -- "$1")
cd "$(dirname "$0")"
py=.venv/bin/python
"$py" runner.py validate --onnx "$model"
work=$(mktemp -d)
echo "Practice results: $work"
"$py" - "$work" <<'PY'
import json, sys
from pathlib import Path
data=json.loads(Path("practice.json").read_bytes())
if data["round"]!="R2":raise ValueError("Run this example in the Temple practice kit.")
for label,folder in [("Entry stance","stance"),("Sensor delay","delay")]:
    case,=[row for row in data["scenarios"] if row["label"]==label]
    subset=dict(data,scenarios=[case],version="temple-example-"+folder)
    (Path(sys.argv[1])/(folder+".json")).write_text(json.dumps(subset,indent=2))
PY
for case in stance delay; do
    "$py" runner.py run --onnx "$model" --suite "$work/$case.json" --out "$work/$case"
    "$py" - "$work/$case" <<'PY'
from pathlib import Path
import sys,json
folder=Path(sys.argv[1])
data=json.loads((folder/"score.json").read_bytes())
env,=data["environments"]
print("\n"+env["environment"]+" | four practice starts")
for run in env["starts"]:
    print(f"  {run['start_tick']/40:4.1f} s   {run['technical']:6.2f}/100   {run['stop_reason']}")
print("Standing-start replay:",folder/"replay.mp4")
PY
done
echo "These are practice examples only. Run test_submission.sh for all 24 practice runs."

