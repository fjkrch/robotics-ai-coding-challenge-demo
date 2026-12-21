# Temple | Round 2 finalist kit

Bangkok time (ICT, UTC+7), December 2026

- 16 December at 17:00 — Submissions open for the four finalists.
- 18 December at 08:00 — Submissions and entry selection close. Select one entry under Submissions and Results before the deadline.
- 18 December at 09:00 — The organizers contact teams directly.
- 18 December at 13:00 — The top two technical entries among teams that pass the safety screen and receive organizer approval qualify for the live G1 session. Judges assess flow, rhythm and transitions, each from 0 to 5, for a total of 15 points. The Technical Report remains mandatory for every submission. Organizers review discrepancies between the report and the submitted work. A confirmed discrepancy may affect the final result. There is no automatic point deduction.

Every attempt requires source code (up to 16 MiB), a self-contained ONNX policy (up to 100,000,000 bytes) and a Technical Report PDF (up to 3 MiB). Each finalist has three attempts. Match all three receipt hashes to your files. Keep credentials out of every upload.

The Round 2 leaderboard shows provisional simulation scores only. It uses your selected verified entry when available, otherwise your latest verified entry. The portal does not compute the final result. The organizer combines technical points out of 100 and live artistry out of 15 separately.

To join the live G1 session, your selected entry must finish at least 18 of 24 portal runs (75%) and receive organizer approval. A higher-scoring team can miss the live final if it fails the safety check. A completed run reaches the end from its assigned starting pose. For example, a team with 90 points and 17 finishes cannot qualify. A team with 80 points and 18 finishes can perform with organizer approval. The leaderboard never shows individual completion counts, safety scores or clearance decisions.

## Practice on your team VM

Use the preinstalled folder below. For a separate installation on Linux, extract the ZIP in a new folder, run bash setup.sh once and substitute that folder for /opt/g1-round2/kit. Keep your work outside the kit. The example is untrained.

    cd /opt/g1-round2/kit
    unset PYTHONPATH
    WORK=$(mktemp -d)
    echo "$WORK"
    bash export_onnx.sh --onnx "$WORK/example.onnx"
    .venv/bin/python runner.py validate --onnx "$WORK/example.onnx"
    bash test_submission.sh --onnx "$WORK/example.onnx" --out "$WORK/demo"

Replace the model path with your own and select a new output folder for each run.

    MODEL="$HOME/dance-work/temple.onnx"
    .venv/bin/python runner.py validate --onnx "$MODEL"
    bash test_submission.sh --onnx "$MODEL" --out "$WORK/run01"
    sha256sum "$MODEL"

Check score.json and evaluator.log for all practice starts. The replay.mp4 file shows the baseline standing start. Practice uses different terrain and domain seeds from the portal. Save your results to durable storage.

## Reference and interface

GVHMR estimates human motion from video. GMR maps it to the G1. The supplied reference-R2.json spans 1,360 control ticks at 40 Hz. Use the full 34-second clock with the correct tick at each pose start. Read interface.json for ordering and transforms. Use ONNX opset 18, input obs [1,80] and output actions [1,23], both float32. Include normalization inside your model.

Read submission.json for file types. Download the finalist PDF from Challenge and Starter Kit for detailed steps and venue observations.

## What to test in practice

Run four starts in six environments, for 24 runs. The set includes baseline, two randomized surfaces, a starting posture offset, delayed sensors, and changing support during the transition. The last three conditions are simulations inspired by venue observations. They do not reconstruct a specific physical run.

A previous venue trial stopped at the balance check. Another finished without the expected right-foot lift. Check the first weight shift and compare the raised foot with the reference in local replays and diagnostics. A completed run can still miss part of the dance. Right-foot height is diagnostic and carries no separate points.

## Two optional practice examples

From the Temple kit directory, run the following command with your exported policy. You can also use the untrained example from the practice instructions.

    bash try_examples.sh "$MODEL"

The script uses only the public practice file. Each of the two examples runs all four starts and writes results to a new temporary directory. The command prints the directory path. Keep a copy of any results you want to reuse.

- **Entry stance** — Watch how the robot moves from a shifted opening pose into the first step. Compare the right foot at eight seconds with the reference. See the standing-start replay in the stance folder.
- **Sensor delay** — Check whether arm movements, foot placement and weight shifts stay in time when sensor readings arrive late. See the standing-start replay in the delay folder.

Each folder contains score.json, evaluator.log and replay.mp4. The replay covers the standing start. The scores cover all four starts. These examples cannot determine eligibility. Run test_submission.sh for the full 24-run practice check. The portal uses separate private conditions.
