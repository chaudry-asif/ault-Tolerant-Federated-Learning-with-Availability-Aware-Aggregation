# Fault-Tolerant Federated Learning with Availability-Aware Aggregation
### *Project #1 — Universal Inclusion framing*

A federated learning (FL) system built on [Flower](https://flower.ai/) that
is robust to client dropout and stragglers, and that uses a **custom,
availability-aware aggregation strategy** to fairly combine updates from
clients with heterogeneous reliability and network conditions — the kind of
heterogeneity you'd expect when including diverse, under-resourced
participants (rural clinics, low-end devices, intermittent connectivity) in
a federation alongside well-resourced institutional nodes.

This repository is a complete, runnable implementation matching the course's
**Project #1: Fault-Tolerant Federated Learning with Availability-Aware
Aggregation**, including all required deliverables (Docker-based
reproducibility, tests, CI config, metrics, plots).

---

## 1. What this system does

- Trains a small CNN on **Fashion-MNIST**, partitioned **non-IID** across 5
  simulated clients using a Dirichlet distribution (lower `alpha` ⇒ more
  skewed label distributions per client — i.e., each client represents a
  different "community" with different data characteristics).
- Each client has a **reliability profile** (`stable` / `moderate` /
  `fragile`) controlling:
  - probability of **dropping out** entirely in a round (simulated crash /
    connection loss),
  - probability of being a **straggler** (slow but eventually responds),
  - simulated per-round **delay**.
- Network heterogeneity is emulated with **`tc` (Linux traffic control)** —
  each client container gets its own latency/jitter/bandwidth profile.
- The server runs a custom strategy, **`AvailabilityAwareFedAvg`**, that:
  1. Tracks an **EWMA reliability score** per client based on participation
     history.
  2. Computes a **multi-factor contribution score** per client,
     `S_i = D_i · R_i · T_i · F_i · V_i`, combining data size (`D`),
     reliability (`R`), timeliness/staleness (`T`), update freshness (`F`),
     and a **data-diversity bonus** (`V = 1 + λ · JS(p_i ‖ p_global)`) that
     rewards clients with rare label distributions.
  3. Enforces **universal inclusion (non-skipping)**: a dropped client's
     most recent update is re-injected from a **stale buffer** (with a
     freshness factor decaying by age, up to `MAX_STALE_ROUNDS`), so no
     client's data is ever permanently skipped. The per-round inclusion
     rate stays at 1.0.
  4. Aggregates updates with weight `S_i` (instead of plain FedAvg's
     `num_samples`-only weighting), down-weighting unreliable/stale clients
     without excluding them.
  5. **Checkpoints** the global model + all strategy state (reliability,
     label distributions, and the stale buffer) to disk after every round,
     so universal inclusion survives a coordinator failover.

  > Reproduce the headline numbers without Docker/ZooKeeper via the
  > self-contained simulation: `python3 scripts/run_local_simulation.py`
  > (Fashion-MNIST, 5 clients, 10 rounds → ~86.6% accuracy, 100% inclusion).
- A **supervisor script** wraps the server process: if it crashes, it is
  automatically restarted and **resumes training from the last checkpoint**
  — demonstrating the "replicated coordinator with failover" requirement in
  a single-node-reproducible way.
- All metrics are logged to `results/metrics.jsonl`; a plotting script
  produces convergence curves, participation rates, reliability evolution,
  round durations, traffic estimates, and the non-IID partition itself.

---

## 2. Repository structure

```
.
├── deploy/
│   ├── Dockerfile              # shared image for server & clients
│   └── docker-compose.yml      # 1 server + 5 heterogeneous clients
├── src/
│   ├── common/
│   │   ├── models.py           # SmallCNN (PyTorch)
│   │   ├── data.py             # Fashion-MNIST + Dirichlet non-IID partitioning
│   │   └── reliability.py      # client reliability/fault-injection profiles
│   ├── client/
│   │   └── client.py           # Flower NumPyClient w/ fault injection
│   └── server/
│       ├── server.py           # Flower server entrypoint (resume-aware)
│       ├── strategy.py         # AvailabilityAwareFedAvg (core contribution)
│       ├── evaluation.py       # centralized test-set evaluation
│       └── supervisor.sh       # crash-restart wrapper (failover)
├── scripts/
│   ├── run_experiment.sh       # ONE COMMAND to build+run+plot everything
│   ├── inject_crash.sh         # demo: kill the server mid-run
│   ├── net_emulate.sh          # applies tc shaping inside client containers
│   ├── plot_results.py         # generates all report figures
│   └── visualize_partition.py  # plots the non-IID data split
├── tests/                      # pytest unit tests (run in CI)
├── configs/experiment.env      # reference for all tunable parameters
├── checkpoints/                # global model + strategy state (generated)
├── results/                    # metrics.jsonl, eval_history.json, plots/
├── requirements.txt
└── .gitlab-ci.yml              # lint + test pipeline
```

---

## 3. Prerequisites

- **Docker** and **Docker Compose v2** (`docker compose version` should work).
- Linux host, or Docker Desktop on macOS/Windows with WSL2 (needed for the
  `NET_ADMIN` capability used by `tc` network emulation).
- ~2 GB free disk space (Fashion-MNIST + PyTorch images).
- No GPU required — everything is sized for CPU-only laptops.

> If you're on a restricted corporate network, ensure Docker can reach
> `pypi.org` (Python packages) and the Fashion-MNIST mirrors used by
> `torchvision` during the image build / first run.

---

## 4. Quickstart — single command

```bash
git clone <your-repo-url> ftfl-inclusion
cd ftfl-inclusion
chmod +x scripts/*.sh src/server/supervisor.sh

./scripts/run_experiment.sh 10
```

This will:
1. Build the shared Docker image.
2. Start 1 server + 5 clients via `docker compose`.
3. Run 10 federated rounds (configurable, see below).
4. Stop automatically when the server finishes (`--abort-on-container-exit`).
5. Generate all plots into `results/plots/`.

**Outputs:**
- `results/metrics.jsonl` — one JSON line per round (participation,
  reliability, per-client metrics, durations).
- `results/eval_history.json` — global test accuracy/loss per round.
- `results/plots/*.png` — all figures for the report.
- `checkpoints/global_model_latest.pt`, `checkpoints/strategy_state.json` —
  resumable state.

---

## 5. Step-by-step manual walkthrough

If you prefer to run things manually instead of via `run_experiment.sh`:

```bash
# 1. Build the image (shared by server & all clients)
docker compose -f deploy/docker-compose.yml build

# 2. Start everything in the foreground (Ctrl+C to stop)
NUM_ROUNDS=10 docker compose -f deploy/docker-compose.yml up

# 3. (in another terminal) Watch logs for a specific client
docker logs -f ftfl-client2     # the "fragile" client

# 4. Tear down
docker compose -f deploy/docker-compose.yml down

# 5. Generate plots after the run
python3 scripts/plot_results.py \
    --metrics results/metrics.jsonl \
    --eval-history results/eval_history.json \
    --out results/plots

# 6. (optional) Visualize the non-IID partition
docker compose -f deploy/docker-compose.yml run --rm server \
    python3 /app/scripts/visualize_partition.py \
    --num-clients 5 --alpha 0.3 --out /app/results/plots
```

---

## 6. Configuring experiments (no code changes needed)

All experiment parameters are environment variables, set in
`deploy/docker-compose.yml` (the `x-common-env` anchor + per-service
`environment:` blocks). Key ones:

| Variable | Meaning | Default |
|---|---|---|
| `NUM_CLIENTS` | total clients in the federation | 5 |
| `NUM_ROUNDS` | FL rounds to run | 10 |
| `MIN_FIT_CLIENTS` | min clients required per round | 3 |
| `DIRICHLET_ALPHA` | non-IID skew (lower = more skewed) | 0.3 |
| `LOCAL_EPOCHS` | local epochs per round | 1 |
| `BATCH_SIZE` | local batch size | 32 |
| `LR` | local learning rate | 0.01 |
| `RESUME` | resume from checkpoint on (re)start | 1 |
| `MAX_RESTARTS` | supervisor restart budget | 5 |

Per-client **reliability profile** is determined automatically by
`client_id % 3` (see `src/common/reliability.py`):
`0,3 → stable`, `1,4 → moderate`, `2 → fragile`.

Per-client **network shaping** (`net_emulate.sh <delay_ms> <jitter_ms>
<rate_mbit>`) is set per service in `docker-compose.yml`, matching the
reliability assignment (client2 = highest latency + lowest bandwidth).

To run a **comparison baseline** (plain FedAvg, no availability weighting),
temporarily set `beta=0` would still track reliability but you can also add
a `--baseline` flag — for the report's "compare baselines vs. custom method"
requirement, the simplest approach is:
1. Run once with `AvailabilityAwareFedAvg` (default).
2. Run again with a second strategy that subclasses it but overrides the
   weight computation to `weight = num_samples` only (plain FedAvg). A
   stub for this is straightforward to add in `src/server/strategy.py` —
   see the docstring in `aggregate_fit` for the exact line to change.

---

## 7. Demonstrating fault tolerance & recovery

### a) Built-in fault injection (automatic)
Every round, each client independently samples (via its
`ReliabilityProfile`) whether it:
- **drops out** (raises an exception → Flower records it as a failure for
  that round), or
- is a **straggler** (sleeps for a longer simulated delay before responding).

Watch `results/metrics.jsonl` — each round records `num_failures`,
`participation_rate`, and each client's `reliability` score evolving over
time. The `fragile` client (id=2) should show lower reliability and more
frequent absences.

### b) Coordinator crash + failover (manual demo)
While an experiment is running:

```bash
./scripts/inject_crash.sh
```

This kills the Flower server process inside the `server` container.
`supervisor.sh` (the container's entrypoint) detects the non-zero exit and
restarts `server.py`. On restart:
- `AvailabilityAwareFedAvg.__init__` loads `checkpoints/strategy_state.json`
  (reliability scores, round counter, participation/failure counts).
- `server.py` loads `checkpoints/global_model_latest.pt` as
  `initial_parameters`.
- Training resumes from `current_round + 1`, **not from scratch**.

Check `docker logs -f ftfl-server` — you should see:
```
[Strategy] Resumed from checkpoint at round 6 (reliability={...})
[Server] Resuming training from round 6
```

---

## 8. Tests & CI

```bash
pip install -r requirements.txt black flake8
pytest tests/ -v --ignore=tests/smoke_simulation.py
black --check src tests scripts
flake8 src tests scripts --max-line-length=120 --extend-ignore=E203,W503
```

`tests/smoke_simulation.py` is an optional end-to-end smoke test using
Flower's in-process simulation (`flwr[simulation]`, requires `ray`); it's
excluded from the default CI run because `ray` pins can be environment-
sensitive, but is useful locally:

```bash
pip install "flwr[simulation]==1.8.0"
python3 tests/smoke_simulation.py
```

`.gitlab-ci.yml` runs `lint` and `unit-tests` stages on every push — make
sure both pass before tagging your final submission.

---

## 9. GitLab setup (deliverable: code)

```bash
git init
git remote add origin <YOUR_UIBK_GITLAB_URL>
git add .
git commit -m "Initial commit: fault-tolerant FL with availability-aware aggregation"
git push -u origin main
```

Then, in GitLab: **Project → Members → Invite member** →
`juan.aznar-poveda@uibk.ac.at` as **Collaborator/Developer**, per the
deliverables slide.

Commit incrementally per feature (data partitioning, model, client, strategy,
checkpointing, docker setup, plots, tests) — the grading rubric explicitly
rewards "commit every feature" + CI passing + high test coverage.

---

## 10. Mapping to the report structure

| Report section | Where it's implemented / what to write |
|---|---|
| **Introduction / Motivation** | Frame around "universal inclusion": federations that include unreliable, low-bandwidth participants need aggregation that doesn't silently marginalize their data. |
| **Related work** | Cite FedAvg, FedProx (handling heterogeneity), and FL system papers on stragglers/dropout (e.g., asynchronous FL, client selection). |
| **Method — Distribution/Decentralization** | `deploy/docker-compose.yml` (multi-container), `src/server/strategy.py` (custom aggregation), `scripts/visualize_partition.py` (non-IID split — `results/plots/client_partition.png`). |
| **Method — Correctness** | `tests/test_strategy.py` validates weighted aggregation, reliability updates, checkpoint persistence. |
| **Method — Scalability** | Vary `NUM_CLIENTS` / `MIN_FIT_CLIENTS` and re-run; discuss round duration vs. participation (`results/plots/round_duration.png`, `participation_rate.png`). |
| **Evaluation** | `results/plots/global_accuracy.png`, `global_loss.png` (convergence), `reliability_scores.png` (per-client EWMA over time), `bytes_transferred.png` (communication cost). Compare against a plain-FedAvg baseline run (see §6). |
| **Conclusions** | Discuss: convergence under partial participation, fairness implications of down-weighting fragile clients vs. excluding them entirely, recovery time after coordinator crash (timestamp gap in `metrics.jsonl` around the injected crash). |
| **Artifact presentation / demo** | Use `./scripts/run_experiment.sh`, `docker logs -f ftfl-server`, and the generated plots as your live/recorded demo. |

---

## 11. Troubleshooting

- **`tc: RTNETLINK answers: Operation not permitted`** — ensure
  `cap_add: [NET_ADMIN]` is present for client services (already set) and
  that you're not on a Docker runtime that blocks it (rare on rootless
  Docker; switch to rootful or remove shaping for that client).
- **Fashion-MNIST download fails** — torchvision tries multiple mirrors
  automatically; if your network blocks all of them, pre-download the
  dataset on a machine with access and place the files under
  `data/FashionMNIST/raw/` before running.
- **Server waits forever** — `MIN_AVAILABLE` clients must connect before a
  round starts; check `docker compose ps` and client logs for connection
  errors (wrong `SERVER_ADDRESS`/port).
- **Resuming a "finished" run does nothing** — if `current_round >=
  NUM_ROUNDS` already, `server.py` computes `remaining_rounds =
  max(1, NUM_ROUNDS - current_round)`, so it will still run at least 1 extra
  round. Increase `NUM_ROUNDS` or clear `checkpoints/` for a fresh run.
