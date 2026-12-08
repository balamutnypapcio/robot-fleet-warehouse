import dataclasses
import json
from pathlib import Path

import pytest

from experiments.kpi import ACTIVITIES, compute_kpis, main
from fleet.events import (
    Arrive,
    Assign,
    Charge,
    Dispatch,
    Enter,
    Load,
    Loaded,
    NewOrder,
    Unload,
    Unloaded,
)
from fleet.state import Order
from sim.scenario import load_scenario, run_scenario
from sim.simulator import LogEntry, read_csv, write_csv

SCENARIO = Path(__file__).resolve().parents[1] / "scenarios" / "default.yaml"
P, LANE, D = (4, 8), (4, 7), (10, 1)
ORDER = Order(id=0, pickup=P, delivery=D, created_at=0.0)

# One robot, one order: waits 2 s, drives 1 s, waits 2 s, drives 1 s to P, loads 10 s,
# drives 1 s to D, unloads 10 s.
ONE_ORDER = (
    LogEntry(0.0, NewOrder(ORDER), None, P),
    LogEntry(0.0, Assign(0, ORDER), 0, (3, 1)),
    LogEntry(0.0, Dispatch(0, P), 0, P),
    LogEntry(2.0, Enter(0, LANE), 0, LANE),
    LogEntry(3.0, Arrive(0), 0, LANE),
    LogEntry(5.0, Enter(0, P), 0, P),
    LogEntry(6.0, Arrive(0), 0, P),
    LogEntry(6.0, Load(0), 0, P),
    LogEntry(16.0, Loaded(0), 0, P),
    LogEntry(16.0, Dispatch(0, D), 0, D),
    LogEntry(16.0, Enter(0, D), 0, D),
    LogEntry(17.0, Arrive(0), 0, D),
    LogEntry(17.0, Unload(0), 0, D),
    LogEntry(27.0, Unloaded(0), 0, D),
)


def test_times_of_one_order():
    k = compute_kpis(ONE_ORDER, duration=3600.0, n_robots=1)
    assert k.robots[0] == {
        "driving": 3.0,
        "blocked": 4.0,
        "working": 20.0,
        "charging": 0.0,
        "with_order": 27.0,
    }
    assert (k.arrived, k.delivered) == (1, 1)
    assert k.lead_times == [27.0]
    assert k.throughput == pytest.approx(1.0)
    assert k.utilisation(0) == pytest.approx(27.0 / 3600.0)


def test_an_activity_still_running_ends_at_the_duration():
    log = (LogEntry(100.0, Charge(0), 0, (3, 1)),)
    k = compute_kpis(log, duration=300.0, n_robots=2)
    assert k.robots[0]["charging"] == 200.0
    assert k.robots[1] == dict.fromkeys(ACTIVITIES, 0.0)
    assert (k.delivered, k.lead_mean, k.lead_max) == (0, 0.0, 0.0)


@pytest.fixture(scope="module")
def batch_run():
    sc = dataclasses.replace(load_scenario(SCENARIO), mode="batch", orders=8)
    result, _ = run_scenario(sc)
    return result


def test_a_simulated_run_is_consistent(batch_run):
    result = batch_run
    k = compute_kpis(result.log, result.time, len(result.state.robots))
    assert result.finished
    assert k.arrived == k.delivered == result.state.delivered == 8
    for times in k.robots:
        assert all(t >= 0 for t in times.values())
        busy = times["driving"] + times["blocked"] + times["working"] + times["charging"]
        assert busy <= result.time + 1e-6  # a robot does one thing at a time
        assert times["with_order"] <= result.time + 1e-6


def test_csv_log_gives_the_same_kpis(batch_run, tmp_path):
    result = batch_run
    path = tmp_path / "run.csv"
    write_csv(result.log, path)
    n = len(result.state.robots)
    direct = compute_kpis(result.log, result.time, n)
    from_csv = compute_kpis(read_csv(path), result.time, n)
    assert from_csv.delivered == direct.delivered
    assert from_csv.lead_mean == pytest.approx(direct.lead_mean, abs=0.01)
    for a, b in zip(from_csv.robots, direct.robots, strict=True):
        assert a == pytest.approx(b, abs=0.05)  # the CSV rounds times


def test_main_writes_a_json_summary(tmp_path, capsys):
    path = tmp_path / "run.csv"
    write_csv(ONE_ORDER, path)
    out = tmp_path / "kpis.json"
    main(["--log", str(path), "--json", str(out)])
    data = json.loads(out.read_text())
    assert data["delivered"] == 1
    assert data["robots"][0]["blocked"] == 4.0
    assert "throughput" in capsys.readouterr().out
