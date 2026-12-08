# robot-fleet-warehouse

Repository for group project - Event Based Control.

Supervisory control of a robot fleet in a grid warehouse: formal model, deadlock-avoiding
supervisor, discrete-event simulator, safety verification and (later) a ROS 2 / Gazebo demo.

## Repository layout

| Directory        | Contents                                                              |
|------------------|-----------------------------------------------------------------------|
| `fleet/`         | Model core - **pure functions only** (no time, no graphics, no ROS)  |
| `sim/`           | Discrete-event simulator and animation                                |
| `verification/`  | Runtime monitors and exhaustive reachability analysis                 |
| `experiments/`   | KPI logging and policy comparison experiments                         |
| `layouts/`       | Warehouse layout files                                                |
| `tests/`         | Pytest test suite                                                     |
| `scenarios/`     | Scenario files for `python -m sim.run`                                |
| `docs/`          | `proposal/` (M1), `formal_model/`, `m2_report/` (M2), `results/`     |
| `ros2_ws/`       | ROS 2 workspace (added later)                                         |

> **Architecture rule:** `fleet/` must not import anything time-, graphics- or ROS-related.
> The simulator and the ROS 2 `fleet_supervisor` node import it unchanged.

## Install

Requires Python 3.10+.

```bash
git clone https://github.com/balamutnypapcio/robot-fleet-warehouse.git
cd robot-fleet-warehouse
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"   # editable install + dev tools (pytest, ruff)
```

## Run tests and linter

```bash
pytest
ruff check .
ruff format --check .   # use `ruff format .` to auto-format
```

CI runs the same three commands on every push and pull request.

## Run the simulator from a scenario

A scenario file in `scenarios/` sets the layout, seed, mode (`continuous` Poisson arrivals or
`batch` of N orders), Qmax, battery and durations; see [`sim/scenario.py`](sim/scenario.py).
To make a new one, copy [`scenarios/default.yaml`](scenarios/default.yaml).

```bash
python -m sim.run scenarios/default.yaml                 # print a summary of the run
python -m sim.run scenarios/default.yaml --seed 7        # override the seed of the file
python -m sim.run scenarios/default.yaml --plot-orders   # plot the generated orders
python -m sim.run scenarios/default.yaml --out run.csv   # write the event log as CSV ...
python experiments/animate.py --replay run.csv --speed 20   # ... and animate it
```

The replay needs `--map <layout>` if the scenario does not use `warehouse_15x8`.

### KPIs of a run

```bash
python -m experiments.kpi scenarios/default.yaml                  # table of KPIs
python -m experiments.kpi scenarios/default.yaml --json kpis.json # ... and a JSON summary
python -m experiments.kpi --log run.csv                           # KPIs of a saved CSV log
python -m experiments.kpi scenarios/rush_hour.yaml --policy proposed   # other scenario and policy
```

The policy is `baseline` or `proposed` (priority rules of issue #16, so far R3 nearest robot and
R4 opportunistic charging); it is set in the scenario file and `--policy` overrides it, also in
`python -m sim.run`.

Per run: throughput (orders/h), mean and max lead time (order -> unloaded). Per robot: time
driving, blocked (waiting for a cell), loading/unloading, charging, and utilisation (share of the
time with an order). See [`experiments/kpi.py`](experiments/kpi.py).

### Run the simulator

```bash
python experiments/demo_run.py                    # one batch run, writes experiments/demo_log.csv
python experiments/animate.py                     # simulate and animate (space pauses)
python experiments/animate.py --map mini --orders 8 --speed 4
python experiments/animate.py --save run.mp4      # .mp4 (needs ffmpeg) or .gif instead of a window
python experiments/animate.py --replay experiments/demo_log.csv   # animate a saved log
```

The CSV log (`write_csv` / `read_csv` in `sim/simulator.py`) has the columns
`time,event,robot,cell,order,delivery,created_at` and holds enough to rebuild every event.

## Verification

```bash
python -m experiments.monitor_runs                          # monitors S1-S3 on long random runs (#11)
python -m verification.reachability --robots 3 --orders 2   # exhaustive reachability, quick (#12)
python -m verification.reachability                         # 4 robots, 4 orders: ~20 min, ~3 GB RAM
```

The output of the full run is in [`docs/results/reachability_4x4.txt`](docs/results/reachability_4x4.txt).

## M2 report

The interim report is [`docs/m2_report/m2_report.tex`](docs/m2_report/m2_report.tex) (compile it
in `docs/m2_report/`, e.g. `pdflatex m2_report.tex` twice). Its numbers and figures come from:

```bash
python -m verification.reachability     > docs/results/reachability_4x4.txt
python -m experiments.monitor_runs      > docs/results/monitor_runs.txt
python -m experiments.m2_kpis           # docs/results/m2_kpis.txt, docs/m2_report/figures/kpis.pdf
```

## Workflow

- Create a branch per issue, open a pull request to `main`.
- `main` is protected: a PR needs green CI and one approving review before merging.
