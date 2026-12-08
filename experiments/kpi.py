"""KPI logging (issue #17): what one simulation run achieved, computed from its event log.

    python -m experiments.kpi scenarios/default.yaml                 # print the KPIs of a run
    python -m experiments.kpi scenarios/default.yaml --seed 7 --json kpis.json
    python -m experiments.kpi --log run.csv                          # KPIs of a saved CSV log
    python -m experiments.kpi scenarios/default.yaml --policy proposed   # the other policy

Per run:
    throughput    delivered orders per hour
    lead time     order created -> its Unloaded event (mean and max, delivered orders only)

Per robot, in seconds:
    driving       Enter -> Arrive
    blocked       waiting for a cell: standing still with a goal (after Dispatch, or after an
                  Arrive that is not at the goal) until the next Enter
    working       Load -> Loaded and Unload -> Unloaded
    charging      Charge -> Charged
    with_order    Assign -> Unloaded; with_order / duration is the utilisation

Only the log is read, so a run and its CSV file (sim.simulator.write_csv) give the same KPIs.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
from dataclasses import dataclass
from pathlib import Path

from fleet.events import (
    Arrive,
    Assign,
    Charge,
    Charged,
    Dispatch,
    Enter,
    Load,
    Loaded,
    NewOrder,
    Unload,
    Unloaded,
)
from sim.scenario import load_scenario, run_scenario
from sim.simulator import LogEntry, read_csv

ACTIVITIES = ("driving", "blocked", "working", "charging", "with_order")


@dataclass
class Kpis:
    duration: float  # seconds of simulated time the KPIs cover
    arrived: int  # orders that arrived (NewOrder events)
    delivered: int  # orders that were unloaded
    lead_times: list[float]  # one per delivered order, in seconds
    robots: list[dict[str, float]]  # per robot: seconds spent in each of ACTIVITIES

    @property
    def throughput(self) -> float:
        """Delivered orders per hour."""
        return self.delivered / self.duration * 3600 if self.duration > 0 else 0.0

    @property
    def lead_mean(self) -> float:
        return statistics.mean(self.lead_times) if self.lead_times else 0.0

    @property
    def lead_max(self) -> float:
        return max(self.lead_times, default=0.0)

    def utilisation(self, i: int) -> float:
        """Share of the time robot i had an order."""
        return self.robots[i]["with_order"] / self.duration if self.duration > 0 else 0.0

    def summary(self) -> dict:
        """Everything as plain numbers, ready for json.dump."""
        return {
            "duration": self.duration,
            "arrived": self.arrived,
            "delivered": self.delivered,
            "throughput_per_hour": self.throughput,
            "lead_time_mean": self.lead_mean,
            "lead_time_max": self.lead_max,
            "blocked_total": sum(r["blocked"] for r in self.robots),
            "charging_total": sum(r["charging"] for r in self.robots),
            "utilisation_mean": statistics.mean(
                self.utilisation(i) for i in range(len(self.robots))
            ),
            "robots": [
                {"robot": i, **times, "utilisation": self.utilisation(i)}
                for i, times in enumerate(self.robots)
            ],
        }


def compute_kpis(log: tuple[LogEntry, ...], duration: float, n_robots: int) -> Kpis:
    """KPIs of one run from its log; activities still running at `duration` end there."""
    robots = [dict.fromkeys(ACTIVITIES, 0.0) for _ in range(n_robots)]
    started = {}  # (robot, activity) -> time the activity started
    goal = {}  # robot -> its goal cell
    order = {}  # robot -> its order
    lead_times = []
    arrived = 0

    def start(i: int, activity: str, t: float) -> None:
        started[(i, activity)] = t

    def stop(i: int, activity: str, t: float) -> None:
        if (i, activity) in started:
            robots[i][activity] += t - started.pop((i, activity))

    for entry in log:
        t, i = entry.time, entry.robot
        match entry.event:
            case NewOrder():
                arrived += 1
            case Assign(order=o):
                order[i] = o
                start(i, "with_order", t)
            case Dispatch(goal=g):
                goal[i] = g
                start(i, "blocked", t)  # lasts 0 s if the robot can go at once
            case Enter():
                stop(i, "blocked", t)
                start(i, "driving", t)
            case Arrive():
                stop(i, "driving", t)
                if entry.cell != goal.get(i):  # not there yet: waits for the next cell
                    start(i, "blocked", t)
            case Load() | Unload():
                start(i, "working", t)
            case Loaded():
                stop(i, "working", t)
            case Unloaded():
                stop(i, "working", t)
                stop(i, "with_order", t)
                lead_times.append(t - order.pop(i).created_at)
            case Charge():
                start(i, "charging", t)
            case Charged():
                stop(i, "charging", t)

    for i, activity in list(started):  # what is still running at the end of the run
        stop(i, activity, duration)
    return Kpis(duration, arrived, len(lead_times), lead_times, robots)


def report(k: Kpis) -> str:
    """Human-readable table of the KPIs."""
    lines = [
        f"duration:    {k.duration:.1f} s",
        f"orders:      {k.arrived} arrived, {k.delivered} delivered",
        f"throughput:  {k.throughput:.1f} orders/h",
        f"lead time:   mean {k.lead_mean:.1f} s, max {k.lead_max:.1f} s",
        "",
        "robot  driving [s]  blocked [s]  working [s]  charging [s]  utilisation",
    ]
    for i, r in enumerate(k.robots):
        lines.append(
            f"{i:5d}  {r['driving']:11.1f}  {r['blocked']:11.1f}  {r['working']:11.1f}  "
            f"{r['charging']:12.1f}  {k.utilisation(i):10.0%}"
        )
    total = k.summary()
    lines.append(
        f"total  blocked {total['blocked_total']:.1f} s, charging {total['charging_total']:.1f} s, "
        f"mean utilisation {total['utilisation_mean']:.0%}"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.kpi", description=__doc__.split("\n")[0]
    )
    parser.add_argument("scenario", type=Path, nargs="?", help="scenario YAML file to simulate")
    parser.add_argument("--seed", type=int, help="override the seed of the scenario file")
    parser.add_argument(
        "--policy", choices=["baseline", "proposed"], help="override the policy of the file"
    )
    parser.add_argument("--log", type=Path, help="read a CSV log instead of simulating")
    parser.add_argument("--json", type=Path, help="also write the KPIs to this JSON file")
    args = parser.parse_args(argv)

    if args.log is not None:
        log = read_csv(args.log)
        n_robots = 1 + max(e.robot for e in log if e.robot is not None)
        k = compute_kpis(log, duration=log[-1].time, n_robots=n_robots)
    elif args.scenario is not None:
        sc = load_scenario(args.scenario)
        if args.seed is not None:
            sc = dataclasses.replace(sc, seed=args.seed)
        if args.policy is not None:
            sc = dataclasses.replace(sc, policy=args.policy)
        result, _ = run_scenario(sc)
        k = compute_kpis(result.log, duration=result.time, n_robots=len(result.state.robots))
    else:
        parser.error("give a scenario file or --log")

    print(report(k))
    if args.json is not None:
        args.json.write_text(json.dumps(k.summary(), indent=2) + "\n")
        print(f"written {args.json}")


if __name__ == "__main__":
    main()
