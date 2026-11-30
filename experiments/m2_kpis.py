"""First simulator KPIs for the M2 report: throughput and order lead time against the arrival rate.

    python -m experiments.m2_kpis    # ~10 min; writes docs/results/m2_kpis.txt and a figure

Every continuous run is scenarios/default.yaml (10 robots, baseline policy, one hour) with another
arrival rate lambda and seed. One batch run (30 orders at t = 0) gives the time to reach s_fin.
The KPIs are computed here from the event log; the full KPI logging is issue #17:

    throughput  delivered orders per hour of simulated time
    lead time   time from the creation of an order to its Unloaded event (delivered orders only)
"""

from __future__ import annotations

import dataclasses
import statistics
import time
from pathlib import Path

import matplotlib.pyplot as plt

from fleet.events import Assign, Charge, NewOrder, Unloaded
from sim.scenario import load_scenario, run_scenario
from sim.simulator import Result

ROOT = Path(__file__).resolve().parents[1]
RATES = [0.01, 0.02, 0.03, 0.04, 0.05, 0.08]  # lambda, orders per second
SEEDS = [1, 2, 3]
OUT = ROOT / "docs" / "results" / "m2_kpis.txt"
FIGURE = ROOT / "docs" / "m2_report" / "figures" / "kpis.pdf"
BLUE, ORANGE = "#257de0", "#f47230"


def kpis(result: Result) -> dict[str, float]:
    """Throughput, lead times and counts of one run, read from its event log."""
    carrying = {}  # robot -> the order it has
    leads = []
    for entry in result.log:
        match entry.event:
            case Assign(robot=i, order=o):
                carrying[i] = o
            case Unloaded(robot=i):
                leads.append(entry.time - carrying.pop(i).created_at)
    return {
        "arrived": sum(isinstance(e.event, NewOrder) for e in result.log),
        "delivered": len(leads),
        "throughput": len(leads) / result.time * 3600,
        "lead_mean": statistics.mean(leads) if leads else 0.0,
        "lead_max": max(leads, default=0.0),
        "charges": sum(isinstance(e.event, Charge) for e in result.log),
    }


def main() -> None:
    default = load_scenario(ROOT / "scenarios" / "default.yaml")
    lines = [
        "Continuous runs: scenarios/default.yaml, 10 robots, baseline policy, 3600 s each",
        "",
        "lambda [1/s]  offered [1/h]  seed  arrived  delivered  throughput [1/h]"
        "  lead mean [s]  lead max [s]  charges",
    ]
    mean_throughput, mean_lead, max_lead = [], [], []
    for rate in RATES:
        runs = []
        for seed in SEEDS:
            sc = dataclasses.replace(default, rate=rate, seed=seed)
            k = kpis(run_scenario(sc)[0])
            runs.append(k)
            lines.append(
                f"{rate:12.3f}  {rate * 3600:13.0f}  {seed:4d}  {k['arrived']:7d}  "
                f"{k['delivered']:9d}  {k['throughput']:16.1f}  {k['lead_mean']:13.1f}  "
                f"{k['lead_max']:12.1f}  {k['charges']:7d}"
            )
            print(lines[-1], flush=True)
        mean_throughput.append(statistics.mean(k["throughput"] for k in runs))
        mean_lead.append(statistics.mean(k["lead_mean"] for k in runs))
        max_lead.append(max(k["lead_max"] for k in runs))

    batch = dataclasses.replace(default, mode="batch", orders=30)
    start = time.perf_counter()
    result, _ = run_scenario(batch)
    k = kpis(result)
    lines += [
        "",
        "Batch run: 30 orders at t = 0, seed 1",
        f"s_fin reached: {result.finished}, after {result.time:.1f} s "
        f"({k['delivered']} delivered, {len(result.log)} events, "
        f"computed in {time.perf_counter() - start:.1f} s)",
        f"lead time: mean {k['lead_mean']:.1f} s, max {k['lead_max']:.1f} s",
    ]
    OUT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-4:]))

    offered = [r * 3600 for r in RATES]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.4))
    left.plot(offered, offered, color="#9c9c9c", lw=1, ls="--", label="offered load")
    left.plot(offered, mean_throughput, color=BLUE, lw=2, marker="o", ms=5, label="delivered")
    left.set_xlabel("orders arriving per hour")
    left.set_ylabel("orders delivered per hour")
    left.set_title("Throughput", loc="left")
    left.legend(frameon=False)
    right.plot(offered, mean_lead, color=BLUE, lw=2, marker="o", ms=5, label="mean")
    right.plot(offered, max_lead, color=ORANGE, lw=2, marker="s", ms=5, label="max")
    right.set_xlabel("orders arriving per hour")
    right.set_ylabel("lead time [s]")
    right.set_title("Order lead time", loc="left")
    right.legend(frameon=False)
    for ax in (left, right):
        ax.grid(color="#e6e6e6", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(bottom=0)
    fig.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE)
    print(f"written {OUT.relative_to(ROOT)} and {FIGURE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
