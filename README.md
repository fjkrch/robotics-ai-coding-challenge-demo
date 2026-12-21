# Robotics AI Coding Challenge

**Chayanin Chamachot, Technical Lead**

November–December 2026 · Bangkok, Thailand

I designed and built the evaluation platform for the [Robot Coding Competition @ Bangkok 2026](https://www.media.mit.edu/events/dancing-robot/), organized by **MIT Media Lab and Bangkok Bank**. I set up AWS GPU workspaces, mentored the teams and tested controllers on a tethered Unitree G1. Ten teams submitted controllers, four advanced to the second round and two performed in the live final.

**[Competition source code](https://github.com/fjkrch/robotics-ai-coding-challenge-demo/tree/main/source)** &nbsp; · &nbsp; **[Try the portal mockup](https://fjkrch.github.io/robotics-ai-coding-challenge-demo/docs/portal/)** &nbsp; · &nbsp; **[Watch the robot](https://fjkrch.github.io/robotics-ai-coding-challenge-demo/docs/demos/)**

## Explore the code

| What I built | Where to start |
| --- | --- |
| Motion preparation | [GMR retargeting](https://github.com/fjkrch/robotics-ai-coding-challenge-demo/blob/main/source/scripts/retarget_gmr.py) and [G1 policy training](https://github.com/fjkrch/robotics-ai-coding-challenge-demo/blob/main/source/training/foot8/ppo6.py) |
| Competition portal | [Flask application](https://github.com/fjkrch/robotics-ai-coding-challenge-demo/blob/main/source/portal/app.py) and [submission records](https://github.com/fjkrch/robotics-ai-coding-challenge-demo/blob/main/source/portal/store.py) |
| Policy evaluation | [MuJoCo runner](https://github.com/fjkrch/robotics-ai-coding-challenge-demo/blob/main/source/kit/runner.py), [scoring engine](https://github.com/fjkrch/robotics-ai-coding-challenge-demo/blob/main/source/ops/strict/engine/engine.py) and [tests](https://github.com/fjkrch/robotics-ai-coding-challenge-demo/tree/main/source/tests) |

## Try the evaluation portal

In the [interactive mockup](https://fjkrch.github.io/robotics-ai-coding-challenge-demo/docs/portal/), switch teams, select one of 24 runs and export the results as CSV. Compare the same starting pose on flat ground and rough terrain to see how an early stop affects the score.

The mockup runs entirely in the browser with fictional teams and simplified practice scores. The source directory contains the original competition modules. The screenshot below shows the results screen from the competition manual.

![Original portal results screen with scores by environment and a replay](docs/portal/results.png)

Open `docs/portal/index.html` locally to use the mockup offline. Run `node --test test/scoring.test.js` from the repository root to check the [demo scoring code](docs/portal/scoring.js).

## The Street routine

[Watch the physical G1 first, then the simulation and evaluation](https://fjkrch.github.io/robotics-ai-coding-challenge-demo/docs/demos/?v=3)

![The original dancer, a MuJoCo simulation and a physical Unitree G1 performing the Street routine side by side](docs/demos/street-preview.gif)

[Physical G1 · 14.4 s](docs/demos/street-real-g1.mp4) &nbsp; / &nbsp; [Simulation · 22.4 s](docs/demos/street-simulation.mp4)

Watch the hands and the weight shift as the dancer steps sideways. The center panel shows the simulated controller. The right panel shows a physical G1 with an overhead safety tether. The preview aligns the dance segments by skipping the simulation's four-second lead-in.

For offline playback, download the repository ZIP, extract it and open [the local video player](docs/demos/index.html). It loops through all three films with sound off. You can turn the music on for the physical G1 clip. Press Play if your browser pauses autoplay.

## One controller in six environments

[Watch the scored replay](https://fjkrch.github.io/robotics-ai-coding-challenge-demo/docs/demos/?v=3#evaluation) · [MP4 · 26.4 s](docs/demos/street-evaluation.mp4)

Each run starts from the same standing pose. Compare flat ground with two rough surfaces, pushes, sensor bias and delay. Yellow arrows show the direction of a push. A fall freezes the points earned. The table separates motion, continuity, torso alignment, foot contact and slip.

This anonymized Round 1 replay shows one of four starting poses. The six-run mean applies only to this pose. The full evaluation covered 24 runs.

## What I built

- **Competition portal.** Teams uploaded ONNX policies, checked a receipt for each submission and selected an entry for judging. The portal ran on AWS EC2 with a Python and Flask application and a SQLite ledger.
- **Motion evaluation.** I used MuJoCo to compare the robot with a reference motion. The evaluator measured joint tracking, torso tilt, continuity, foot contact and slip. A policy could keep its balance and still lose points for missing a step.
- **Physical testing.** In the final round, each policy faced four starting poses across six environments. The safety screen required at least 18 completed trials out of 24 and organizer approval. The two eligible teams with the highest technical scores advanced to the live performance.

## From motion to judging

```mermaid
flowchart TD
    A[Human motion] --> B[GVHMR pose estimation]
    B --> C[GMR retargeting to the G1]
    C --> D[Reference motion]
    D --> E[Team training and practice]
    E --> F[ONNX submission and receipt]
    F --> G[Isolated MuJoCo evaluation]
    D --> G
    G --> H[Technical score out of 100]
    G --> I[Private safety review]
    I --> J[Top two eligible teams by technical score]
    H --> J
    J --> K[Live performance on the G1]
    K --> L[Artistry score out of 15]
    L --> M[Final result out of 115]
    H --> M
```

## How I checked the system

The same 44 regression tests passed on Windows and Linux. A separate exercise ran 72 simulated trials with generated models to check scoring, early stops and video export. The tests also covered invalid models, receipt integrity, permission boundaries and recovery from a database backup. These checks measure the platform's behavior. They do not establish that a controller is safe to run on a robot.
