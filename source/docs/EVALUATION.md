# Evaluation and competition rules

[Architecture](ARCHITECTURE.md) · [Public source guide](../README.md)

## Which answer comes from which system?

| Question | Source of truth |
| --- | --- |
| Did the portal receive the exact files? | Receipt ID, hashes, time and attempt in SQLite |
| Can the model execute? | Isolated ONNX validator and runtime |
| How well did the robot follow the reference? | Technical evaluator for the relevant round |
| Which entry counts? | Team selection at close, subject to documented organizer review |
| Did it finish enough Temple runs? | Private count from 24 verified starts |
| Who performs live? | Two highest Round 2 technical scores among eligible teams, confirmed by officials |
| Who wins? | Officials add Round 2 technical and live artistry scores |

Evidence approval certifies the evaluation record. It does not mean that the policy stayed upright, won a place or passed a hardware check. An ONNX file may be structurally valid and fall in every trial.

## Timeline and submission contract

All times below use Asia/Bangkok, UTC+7, in December 2026. They describe this event only.

| Event | Time | Control |
| --- | --- | --- |
| Street submissions and selection close | 16 December, 12:00 | Fixed deadline |
| Round 1 final publication | After verification | Organizer publishes the verified ordering and advances four teams |
| Temple kit and submission opening | 16 December, 17:00 | Configure the scheduled start and authorize Round 2 separately |
| Temple submissions and selection close | 18 December, 08:00 | Fixed deadline |
| Organizer notification | 18 December, 09:00 | Direct communication outside the portal |
| Live session and judging | 18 December, 13:00 | Organizer releases judging at or after this time |

A configured opening is inclusive. A deadline is exclusive. A request that begins before close can still be too late if the new receipt reaches its acceptance check after close. Three attempts are configured per team per round by default. Finalists use their existing accounts. A new database has no scheduled start by default.

| Slot | Street | Temple | Maximum |
| --- | --- | --- | --- |
| Source, one `.zip`, `.py`, `.txt`, `.ipynb` or `.tar.gz` | Required | Required | 16 MiB = 16,777,216 bytes |
| Self-contained `.onnx` | Required | Required | 100 MB = 100,000,000 bytes |
| Technical Report `.pdf` | Not accepted | Required every attempt | 3 MiB = 3,145,728 bytes |

The total HTTP limit is 120,000,000 bytes including multipart framing. The three file limits together consume 119,922,944 bytes. A reverse proxy with a smaller limit will reject otherwise valid uploads. A report discrepancy triggers review. A confirmed discrepancy may affect the result through an organizer decision. The program applies no automatic deduction.

## Policy contract

The authoritative mapping is [interface.json](../kit/interface.json). Both rounds use a single float32 input `obs` of shape `[1,80]` and a single float32 output `actions` of shape `[1,23]`, ONNX opset 18, IR at most 10. Include normalization in the exported model. External weights and unsupported graphs are rejected.

| Zero-based indices | Count | Meaning |
| --- | ---: | --- |
| 0–2 | 3 | Pelvis angular velocity in rad/s |
| 3–5 | 3 | Gravity direction in the pelvis frame |
| 6–8 | 3 | Forward, lateral and yaw command, zero here |
| 9–10 | 2 | Sine and cosine of progress through the entire routine |
| 11–33 | 23 | Joint positions minus default pose, in radians |
| 34–56 | 23 | Joint velocities in rad/s |
| 57–79 | 23 | Previous raw actions, zero on reset |

At tick `t`, the clock angle is `2π × (t mod N) / N`. A later starting pose preserves its position in the dance. There is no short repeating walking clock. Each normalized action becomes a target through `clip(default + scale × action, joint limits)`. The runner checks output shape, finiteness and a maximum absolute raw value of 50. Reference frames, score components and private scenario values are evaluator-side data.

The practice model uses 40 Hz control and 400 Hz physics. These are simulation settings. A hardware controller needs its own approved interface and operating limits.

## Motions and trials

| Routine | Full duration | Control ticks | Start ticks | Environments | Runs |
| --- | ---: | ---: | --- | ---: | ---: |
| Street base | 22.4 s | 896 | 0, 256, 448, 640 | 3 | 12 |
| Street strict | 22.4 s | 896 | 0, 256, 448, 640 | 6 | 24 |
| Temple | 34.0 s | 1,360 | 0, 332, 680, 1,028 | 6 | 24 |

Temple includes an opening hold, transition into the routine, dance, return and final hold. Starting at tick 1,028 leaves 332 ticks. A completed run must reach the end of that remaining segment. The six Temple categories cover baseline, two randomized conditions, entry stance, sensor delay and support transfer. A practice result is useful for debugging and cannot be substituted for a private result.

The ZIP uses the public practice configuration. The organizer creates separate frozen cases once per suite. Up to three environments run concurrently. The standard MP4 shows the baseline standing start. Inspect the per-start data to understand the other cases.

## Base technical score

[Street runner](../kit/runner-R1.py) · [Temple runner](../kit/runner.py)

Each start contributes at most 100 points. Define `Q(x,a,b) = clamp((b − x)/(b − a), 0, 1)` and let `N` be the remaining expected frame count. The runner stops on a non-finite simulation or loss of balance. In these simulations the loss-of-balance test uses a base height below 0.42 m or torso up component below 0.45. These are evaluator thresholds only.

| Metric | Maximum | Measurement |
| --- | ---: | --- |
| Joint pose | 45 | Frame mean absolute angle error across joints, Q from 5° to 25°, summed over N |
| Continuity | 20 | Completed frames divided by N |
| Tilt | 15 | Angle between simulated and reference base-up vectors, Q from 5° to 25°, summed over N |
| Contact | 10 | Matching left and right stance states divided by 2N |
| Slip | 10 | Q from 3 to 15 cm/s at supported contacts, divided by expected stance foot-frames, with a minimum divisor of one |

Only completed frames earn credit. Missing frames remain in the denominator. Support requires more than 5 N of normal force at the foot. The horizontal speeds of loaded contact points are averaged per foot. A foot expected to bear weight but off the ground cannot earn slip credit for that frame. Each environment averages the four starting-pose totals. The technical result averages the environments equally. Later starts therefore receive the same weight as longer starts.

## Street strict scoring

The [strict engine](../ops/strict/engine/engine.py) calculates a separate, versioned result. A Street practice receipt alone cannot reproduce it. The engine measures pose and body landmarks, changes in tracking error, tilt, foot state and slip. Continuous error measures use `1 / (1 + (error / half-credit scale)²)`. The engine weights active motion and holds separately and measures contact recall for both stance and swing.

| Component | Points | Component | Points | Component | Points |
| --- | ---: | --- | ---: | --- | ---: |
| Joint tracking | 30 | Feet | 10 | Wrists | 5 |
| Completion | 10 | Velocity | 6 | Smoothness | 4 |
| Tilt | 15 | Contact | 10 | Slip | 10 |

The coordinator expects 24 runs, reconciles the 12 shared cases with the base evaluation and checks the model hash, generation, engine and score bounds. The strict points are averaged across the 24 runs. The provisional publisher favors an available verified selected entry, otherwise a verified fallback. Before final publication the organizer must check every selected receipt against the strict snapshot. The frozen ranking uses descending score and the team ID for deterministic ordering of equal values.

## Temple safety and live judging

1. Confirm that the score has the six expected environments in order, each with exactly the four expected start ticks and the correct remaining duration. Missing or malformed evidence yields no valid screen.
2. Count only starts with `stop_reason == "clip_complete"` and `completed_frames == total_frames`. At 17 of 24 the check fails. At **18 of 24** it passes. Organizer clearance remains necessary.
3. Keep individual completion counts, private trial data and clearance decisions off the team-facing board and receipts. The board is provisional. A team with 97 technical points and 17 finishes can rank over a team with 90 points and 18 finishes while remaining ineligible.
4. Officials verify the selected receipts and identify the two highest technical scores among eligible teams. Check the published event instructions before resolving an unaddressed tie or a shortage of eligible teams. No extra tie-break is assumed here.
5. Enable judging at or after 13:00 ICT. Each judge selects an integer from 0 to 5 for each of Flow, Rhythm and Transitions. Use the [rubric](rubric.json) and the [printable sheet](round-2-handoff.pdf). A duplicate vote by the same judge for the same receipt is rejected.
6. Use the organizers' confirmed artistry mark out of 15. **Final total = Round 2 technical points + live artistry points.** The maximum is 100 + 15 = 115. For example, 91.25 technical points and 12 artistry points give 103.25. No separate safety bonus or report points are added.

The judge queue uses clearance and release status. It can list more than two approved entries. The portal does not automatically restrict the queue to the two highest eligible teams, choose an aggregation method across judges, calculate the final 115-point award or publish it. Confirm the two performing teams independently and record the official adjudication outside this board.
