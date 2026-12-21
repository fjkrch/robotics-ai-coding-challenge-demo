# Architecture

[Home](../README.md) · [Rules and scoring](EVALUATION.md)

## Service boundaries

A single organizer host owns the transaction ledger. Browsers interact with Flask through Waitress. Practice machines run an independent evaluator from a per-round ZIP and communicate with the portal only through the web interface. A team VM outage does not remove an existing receipt.

```mermaid
flowchart LR
    subgraph Participant
        T[Browser]
        P[Team VM or local machine]
        P -->|Source and ONNX, plus R2 PDF| T
    end
    O[Organizer browser]
    J[Judge browser]
    subgraph Host["Organizer Linux host"]
        X[HTTPS proxy]
        W[Waitress and Flask]
        K[Round-specific ZIP and guide]
        D[(SQLite WAL)]
        C[Worker coordinator]
        V[(Frozen private suites)]
        R[Strict R1 coordinator]
        S[Atomic score snapshot]
        subgraph Isolation["Transient units as hd-eval"]
            E[MuJoCo and ONNX Runtime]
            H[Strict scoring engine]
        end
        X --> W
        W --> K
        W <--> D
        D <--> C
        V --> C
        C -->|Read-only job| E
        E -->|Validated output| C
        D -->|Read-only| R
        V --> R
        R <--> H
        R --> S
        S --> W
    end
    T --> X
    O --> X
    J --> X
    K -->|Practice only| P
```

| Component | Owner | Input | Output |
| --- | --- | --- | --- |
| [Public entry point](../ops/public.py) | Web service account | Forwarded HTTPS and client address from one trusted loopback proxy | Login-gated HTTP, no-index headers |
| [Application](../portal/app.py) | Web service account | Sessions, forms, multipart bodies, role and round | HTML, receipts, restricted downloads, decisions |
| [Auth](../portal/auth.py) and [store](../portal/store.py) | Web service account | Accounts, clock, transactions | Server-side sessions, per-team receipts, audit |
| [Coordinator](../portal/worker.py) | Privileged scheduler | Pending receipt, pinned robot and evaluator | One isolated job and a validated result per generation |
| [Evidence approval](../portal/evidence.py) | Same transaction as worker completion | Complete result, matching generation, file hashes, artifacts | Audited evidence approval |
| [Street engine](../ops/strict/engine/engine.py) | Isolated service | Approved Street model and strict scenario set | 24 trial rows |
| [Strict coordinator](../ops/strict/coordinator.py) and [publisher](../ops/strict/publish.py) | Organizer | Verified score rows, read-only ledger | Per-receipt results and atomic provisional board |
| [Build tool](../scripts/build_kit.py) | Release maintainer | Versioned source, public cases, locked Unitree assets | Two allowlisted practice ZIPs and a guide |

## One submission, end to end

```mermaid
sequenceDiagram
    participant Team
    participant Web
    participant DB as SQLite
    participant Worker
    participant Job as Isolated runner
    Team->>Web: Sign in and submit files with CSRF token
    Web->>Web: Verify role, round access, confirmation, slots and sizes
    Web->>DB: BEGIN IMMEDIATE, look up source and policy hashes
    alt Identical upload
        DB-->>Web: Original receipt, unchanged attempt count
    else Existing pair but different Round 2 report
        Web-->>Team: 409, original attachment retained
    else New entry
        Web->>DB: Check time, quota and storage, stream BLOBs, append audit
        DB-->>Web: Commit queued receipt
    end
    Web-->>Team: Receipt ID and file hashes
    Worker->>DB: Claim next job and capture generation
    Worker->>Job: Bind input read-only, separate writable output
    Job-->>Worker: Rejection or score, diagnostics and replay
    Worker->>Worker: Check files, lineage, case coverage and score ranges
    Worker->>DB: Commit outcome, private details and evidence audit
    Team->>Web: Inspect receipt and choose an entry before the deadline
```

The upload request never imports participant code or opens an ONNX inference session. It stores data first. Validation in the worker can reject a previously accepted upload. A selection can therefore point to a job that has not finished. Receipt creation and eligibility are distinct events.

### State transitions

```mermaid
stateDiagram-v2
    [*] --> queued: Successful new submission
    queued --> running: Worker claim
    running --> queued: Interrupted coordinator restarts
    running --> rejected: Invalid ONNX or contract
    running --> error: Infrastructure or evidence failure
    running --> scored: Valid output, even if the robot fell
    error --> queued: Audited retry
    scored --> queued: Audited retry
```

- The only worker holding the private lock processes the queue. There may be parallel scenarios inside one job. Multiple web threads do not create multiple evaluators.
- On restart the worker stops orphaned units associated with its job spool and requeues interrupted rows. A retry advances the generation. Old work cannot approve a newer generation.
- Evidence approval requires a matching private result, an MP4 signature, a log, a valid score, the correct lineage and an unpublished round. A rejected or errored run is never automatically approved.
- A team may replace its selection before close. A rejected selection after close requires explicit organizer review. The organizer confirms the exact rejected receipt and records a reason to exclude it. Neither the receipt nor its audit trail is deleted.
- Re-evaluating a selected Temple submission resets its safety decision. Superseded live marks are archived. Provisional leaderboard fallback never silently selects a different model for live deployment.

## Data ownership

| Table or file | Purpose and lifetime | Access |
| --- | --- | --- |
| `users`, `teams` | Password hashes, role assignment, team labels and VM instructions | Application and authorized organizers |
| `auth_sessions`, `login_limits` | Hashed tokens and rate-limit buckets, timed using the real clock | Authentication layer |
| `settings`, `rounds`, `checks` | Release switches, scheduling, quotas and handover notes | Organizer |
| `uploads` | Durable ID, team, round, attempt number, immutable attachments, hashes, manifest and mutable evaluation state | Team-scoped read, worker updates, organizer review |
| `selections` | One receipt per team and round | Owning team before close, staff review |
| `private_results` | Internal diagnostics keyed by receipt and generation | Organizer only |
| `decisions` | Advancement, rank and clearance | Organizer. Public projections are filtered |
| `judge_marks`, `judge_mark_history` | Three live marks per judge and receipt, plus retry history | Judge-specific input and organizer review |
| `audit` | Real timestamp, actor, action, target and detail | Append-only through application SQL triggers |
| `runsets` | Legacy snapshot storage defined in the schema | Preserve on migration |
| Frozen run directories | Exact private manifests, runner, reference, interface and lock hash | Root-owned, outside the source tree |
| Strict score directory | Generation-specific documents plus a versioned leaderboard snapshot | Coordinator writes, portal reads |

SQLite uses WAL mode, foreign keys and a busy timeout. Write operations use explicit transactions. Triggers protect receipt identity, uploaded bytes and history. Database administrators still control the underlying files. Store independent backups and restrict OS access.

## Web interface

The web application uses server-rendered Jinja templates. [Browser JavaScript](../portal/static/ui.js) reports upload progress, disables repeat clicks and redirects to the receipt. The server enforces the same checks for requests without JavaScript.

| Route | Access and behavior |
| --- | --- |
| `GET/POST /login`, `POST /logout` | Session setup, login throttling, token revocation |
| `GET /health` | Loopback probe. Public wrapper requires authentication |
| `GET /`, `/manual`, `/handoff`, `/rules`, `/connection` | Role-specific pages. Public mode gates the manual and handoff |
| `GET /kit`, `/starter-kit.zip`, `/kit/round-2-handoff.pdf` | Add `?r=R1` or `?r=R2`. Check team eligibility and round availability |
| `GET /submit`, `POST /api/submissions` | Contestant multipart form with `source`, `policy`, `confirm=yes` and R2 `report` |
| `GET /history`, `/result/<id>`, `/api/receipts/<id>` | Owning team or organizer. Receipt round governs disclosure, including when a query string claims another round |
| `POST /api/select/<id>` | Explicit team selection subject to deadline and validity |
| `GET /artifact/<id>/<name>` | Authorizes each artifact separately. Report bytes are rehashed before the organizer download |
| `GET /leaderboard` | Provisional technical ranking or frozen Street result |
| `GET /admin`, `/settings`, `POST /ops/<action>` | Organizer-only review, scheduling, retry, release and publication controls |
| `GET /judge`, `POST /judge/<code>` | Blind live marking after release, one record per judge and receipt |

For JSON responses send `Accept: application/json` on a valid session and include `X-CSRF-Token` on mutations. The HTML form accepts its generated `csrf` field. Typical outcomes are 201 for a new receipt, 200 for a matching repeat, 401 or 403 for an access failure, 404 for an unavailable resource, 409 for a state conflict, 413 for an oversized body, 422 for invalid content, 429 for throttling and 503 for temporary capacity issues.

## Boundaries worth preserving

1. The practice ZIP builder enumerates every public member. An organizer manifest or database cannot enter the ZIP by an accidental recursive directory copy.
2. The browser cannot supply a filesystem path, test seed, service property or runner version to the worker. The coordinator stages the policy as data and does not execute submitted source.
3. The worker compares evaluator, interface, reference, robot, policy and source hashes. An evaluator label alone cannot establish identity.
4. Publication reads the approved generation. The strict publisher uses a file lock, read-only database transaction and atomic replacement. The web application checks the snapshot against the ledger.
5. The organizer's safety decision, evidence verification, team selection and final judging are independent controls. See [Evaluation](EVALUATION.md) for the consequences of each.
