# Competition source code

The Robotics AI Coding Challenge asked teams to make a 23-joint Unitree G1 perform Thai dance. The two rounds used the Street and Temple routines. This public edition contains the competition software, practice data, training examples and regression tests. It omits participant submissions, account records, cloud access details, deployment automation and private judging scenarios.

[Try the interactive mockup](https://fjkrch.github.io/robotics-ai-coding-challenge-demo/docs/portal/) · [Watch the G1](https://fjkrch.github.io/robotics-ai-coding-challenge-demo/docs/demos/) · [Architecture](docs/ARCHITECTURE.md) · [Evaluation rules](docs/EVALUATION.md)

## Follow a submission through the system

| Stage | Code | What to look for |
| --- | --- | --- |
| Prepare motion | [GMR retargeting](scripts/retarget_gmr.py) | Map a human motion sequence to the G1 joint order. |
| Train a policy | [Street PPO](training/foot8/ppo6.py) and [Temple training](training/temple34/train.py) | Compare the two training approaches and their environments. |
| Package the controller | [Observation and action interface](kit/interface.json) | Each inference maps 80 inputs to 23 joint commands. |
| Choose an entry | [Flask application](portal/app.py) and [SQLite storage](portal/store.py) | Follow an upload from the submitted files to a selected receipt. |
| Run in MuJoCo | [Street](kit/runner-R1.py) and [Temple](kit/runner.py) | Inspect the ONNX interface checks, starting poses and per-frame metrics. |
| Review the result | [Worker](portal/worker.py), [Street scoring engine](ops/strict/engine/engine.py) and [evidence checks](portal/evidence.py) | Trace how the system separates practice scores from verified results. |

## Rebuild the practice kits and run the tests

Use a fresh Python 3.13 environment. From this directory, run the commands below. The fetch step downloads the pinned Unitree files and checks them against [the asset manifest](asset-lock.json). The tests create temporary data, without connecting to a robot or an event server.

```sh
python -m pip install -r requirements-web.txt numpy==2.5.5 pytest==9.0.3
python scripts/fetch_assets.py --verify
python scripts/build_kit.py
python scripts/build_kit.py --verify
python -m pytest -q tests
```

The two generated archives appear under `build/`. For simulation, unzip one and follow its bundled instructions. The historical [Street guide](kit/README.md) and [Temple guide](kit/README-R2.md) describe the December 2026 competition. Access instructions and deadlines in those guides applied to the original event.

The training experiments expect additional CUDA tools, motion data and local paths. The Linux worker also depends on isolated services. Neither is needed for the regression tests. The public edition does not recreate the original deployment or provide a hardware controller.

## Portal screens

These examples come from the competition's training manual. The [browser mockup](../docs/portal/) is a separate demonstration with invented team scores.

| Submitting a policy | Reading a result |
| --- | --- |
| ![Submission form](portal/static/manual/submit.png) | ![Results with the technical score and replay panel](portal/static/manual/results.png) |

## Components and notices

The model downloader uses [Unitree ROS](https://github.com/unitreerobotics/unitree_ros) and preserves its upstream notice. The motion workflow uses [GVHMR](https://github.com/zju3dv/GVHMR) and [GMR](https://github.com/YanjieZe/GMR) as external projects. The Thai font is distributed with its [SIL Open Font License](portal/static/OFL-NotoSansThai.txt).
