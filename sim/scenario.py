"""Scenario file (YAML): everything needed for one simulation run.

    name: default
    layout: ../layouts/warehouse_15x8.yaml   # relative to the scenario file
    seed: 1
    mode: continuous                         # continuous | batch
    continuous: {rate: 0.02, duration: 3600}  # lambda (orders per second), run length
    batch: {orders: 30}                       # N orders at t = 0
    queue_max: 20                            # Qmax
    battery: {capacity: 400, reserve: 3}     # B, b_res (in moves)
    policy: {name: baseline, b_low: 100}     # baseline or proposed; proposed also takes b_opp
    durations: {move: [1.0, 1.5], ...}        # [low, high] ranges, see sim.simulator.Durations

Every key is required except policy.name (default baseline) and policy.b_opp (default b_low,
so R4 does nothing). Only the block of the chosen mode is used, so switching modes means
changing one line.

continuous: Poisson order arrivals with rate lambda; the run stops after `duration` seconds.
batch: N orders at t = 0; the run stops when nothing more can happen, i.e. in s_fin (all
delivered, every robot idle on a charger or parking place) or when stuck.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from random import Random

import yaml

from fleet.guards import Model
from fleet.layout import load_layout
from fleet.routes import build_routes
from fleet.state import Order, initial_state
from fleet.supervisor import BaselinePolicy, ProposedPolicy, Supervisor
from sim.orders import batch_orders, poisson_orders
from sim.simulator import Durations, Result, Simulator


@dataclass(frozen=True, slots=True)
class Scenario:
    name: str
    layout: Path  # absolute path of the layout YAML
    seed: int
    mode: str  # "continuous" or "batch"
    rate: float  # lambda, continuous mode only
    duration: float  # time limit, continuous mode only
    orders: int  # N, batch mode only
    queue_max: int  # Qmax
    capacity: int  # B
    reserve: int  # b_res
    b_low: int
    durations: Durations
    policy: str = "baseline"  # "baseline" or "proposed" (issue #16)
    b_opp: int = 0  # proposed policy: idle robots below b_opp charge when a charger is free


def load_scenario(path: str | Path) -> Scenario:
    """Read a scenario file; a relative layout path is taken relative to the file."""
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data["mode"] not in ("continuous", "batch"):
        raise ValueError(f"mode must be continuous or batch, got {data['mode']!r}")
    policy = data["policy"].get("name", "baseline")
    if policy not in ("baseline", "proposed"):
        raise ValueError(f"policy.name must be baseline or proposed, got {policy!r}")
    return Scenario(
        name=data["name"],
        layout=(path.parent / data["layout"]).resolve(),  # an absolute path stays as it is
        seed=data["seed"],
        mode=data["mode"],
        rate=data["continuous"]["rate"],
        duration=float(data["continuous"]["duration"]),
        orders=data["batch"]["orders"],
        queue_max=data["queue_max"],
        capacity=data["battery"]["capacity"],
        reserve=data["battery"]["reserve"],
        b_low=data["policy"]["b_low"],
        durations=Durations(**{key: tuple(value) for key, value in data["durations"].items()}),
        policy=policy,
        b_opp=data["policy"].get("b_opp", data["policy"]["b_low"]),
    )


def build_model(sc: Scenario) -> Model:
    """The fixed model data of the scenario: layout, routes, Qmax, b_res and B."""
    layout = load_layout(sc.layout)
    return Model(
        layout=layout,
        routes=build_routes(layout),
        q_max=sc.queue_max,
        b_res=sc.reserve,
        capacity=sc.capacity,
    )


def check_energy(sc: Scenario, model: Model) -> None:
    """Raise ValueError if B or b_low is below the largest energy need of an order.

    The need is the largest feas bound from a home cell h (charger or parking place):
    max over h, p, d of delta(h, p) + delta(p, d) + max over c of delta(d, c) + b_res.
    Without this check a wrong scenario does not crash, the robots just get stuck.
    """
    layout, delta = model.layout, model.routes.delta
    need = max(
        delta(h, p) + delta(p, d) + max(delta(d, c) for c in layout.chargers) + model.b_res
        for h in layout.chargers + layout.parkings
        for p in layout.pickups
        for d in layout.deliveries
    )
    if sc.capacity < need or sc.b_low < need:
        raise ValueError(
            f"battery.capacity ({sc.capacity}) and policy.b_low ({sc.b_low}) must be at least "
            f"{need}, the largest energy need of an order"
        )


def run_scenario(sc: Scenario) -> tuple[Result, list[Order]]:
    """Simulate the scenario from s0; return the result and the generated orders.

    The one scenario seed gives three separate random streams: orders (seed), durations
    (seed + 1) and the policy (seed + 2). Continuous mode stops at the duration; batch mode
    runs until nothing more can happen (result.finished tells whether s_fin was reached).
    Batch orders enter as NewOrder events at t = 0, so N > Qmax works: the simulator keeps the
    extra orders waiting until the queue has room.
    """
    model = build_model(sc)
    check_energy(sc, model)
    rng = Random(sc.seed)
    if sc.mode == "continuous":
        orders = poisson_orders(model.layout, sc.rate, sc.duration, rng)
    else:
        orders = batch_orders(model.layout, sc.orders, rng)
    if sc.policy == "proposed":
        policy = ProposedPolicy(b_low=sc.b_low, b_opp=sc.b_opp, seed=sc.seed + 2)
    else:
        policy = BaselinePolicy(b_low=sc.b_low, seed=sc.seed + 2)
    sim = Simulator(model, Supervisor(model, policy), durations=sc.durations, seed=sc.seed + 1)
    s0 = initial_state(model.layout, capacity=sc.capacity)
    time_limit = sc.duration if sc.mode == "continuous" else None
    return sim.run(s0, orders, time_limit=time_limit), orders
