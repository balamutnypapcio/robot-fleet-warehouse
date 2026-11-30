"""Exhaustive reachability analysis on the reduced instance (proposal Sec. 2.6), issue #12.

    python -m verification.reachability                         # 4 robots, 4 orders (~25 min)
    python -m verification.reachability --robots 3 --orders 2   # a quick run

Starting from s0, a breadth-first search (BFS) applies every enabled event to every state it
finds, until no new states appear. This visits every reachable state, in every order of events
the real system could produce, not only the ones a policy would choose. Two searches:

1) without safe(): stop at the first deadlock and print the shortest trace that leads to it;
2) with safe(): no collision (S1) or deadlock (S3) state is reachable, and s_fin is reachable
   from every reachable state (checked by a BFS backwards from the s_fin states).

Collisions and deadlocks are found with the runtime monitors of issue #11, not with safe().

Reduced instance: the mini layout, up to 4 robots, a batch of orders, battery ignored. To keep
the number of states small, the search uses these reductions:

    battery  every battery is reset to full after each event, so states that differ only in
             the battery are one state (S2 is checked by the monitors in the simulations)
    R1       a robot without an order is sent home (charger or parking) only from a pick-up or
             delivery station; with the battery ignored, trips from home to home are not needed
    R2       Load, Unload and Charge end at once (with Loaded, Unloaded, Charged): during an
             operation the robot stands in a dead-end buffer cell and changes nothing for others
    R3       Enter ends at once with its Arrive: the deadlocks are the same, because a moving
             robot can always arrive, and arriving earlier only frees a cell sooner
"""

from dataclasses import replace
from pathlib import Path

from fleet.events import (
    CONTROLLABLE,
    Arrive,
    Charge,
    Charged,
    Dispatch,
    Enter,
    Event,
    Load,
    Loaded,
    Unload,
    Unloaded,
)
from fleet.guards import Model, enabled_events
from fleet.layout import load_layout
from fleet.routes import build_routes
from fleet.safety import safe
from fleet.state import Order, SystemState, initial_state
from fleet.transitions import next_state

LAYOUTS = Path(__file__).resolve().parents[1] / "layouts"
CAPACITY = 1000  # "battery ignored": far more than any route of mini layout requires
OPERATION_END = {Load: Loaded, Unload: Unloaded, Charge: Charged}


def mini_instance(n_robots: int, n_orders: int) -> tuple[Model, SystemState]:
    """Model and s0 of the reduced instance: the mini layout, n_robots and a batch of n_orders.

    The robots start as in initial_state (C1, C2, K1, K2) and only the first n_robots are kept.
    Order k goes from P1 (k even) or P2 (k odd) to D1; all orders are in the queue at the start.
    """
    layout = load_layout(LAYOUTS / "mini.yaml")
    model = Model(
        layout=layout, routes=build_routes(layout), q_max=n_orders, b_res=0, capacity=CAPACITY
    )
    orders = [
        Order(
            id=k,
            pickup=layout.pickups[k % len(layout.pickups)],
            delivery=layout.deliveries[0],
            created_at=0.0,
        )
        for k in range(n_orders)
    ]
    s0 = initial_state(layout, orders, capacity=CAPACITY)
    return model, replace(s0, robots=s0.robots[:n_robots])


def ignore_battery(s: SystemState, capacity: int) -> SystemState:
    """Copy of s with every battery full, so states that differ only in the battery become one."""
    robots = tuple(replace(r, battery=capacity) for r in s.robots)
    return replace(s, robots=robots)


def allowed(s: SystemState, e: Event, model: Model, use_safe: bool) -> bool:
    """Whether the search tries event e: every uncontrollable event, and the controllable ones
    that the supervisor allows (safe(s, e) if use_safe), except trips home that start at home.
    """
    if type(e) not in CONTROLLABLE:
        return True
    if type(e) is Dispatch:
        r = s.robots[e.robot]
        stations = model.layout.pickups + model.layout.deliveries
        if r.order is None and r.held[0] not in stations:
            return False  # R1: a robot without an order leaves only a pick-up or delivery station
    return not use_safe or safe(s, e, model)


def successors(s: SystemState, model: Model, use_safe: bool) -> list[tuple[Event, SystemState]]:
    """Every (event, next state) pair of s, with the reductions R1-R3 of the module docstring."""
    result = []
    for e in enabled_events(s, model):
        if not allowed(s, e, model, use_safe):
            continue
        t = next_state(s, e, model)
        if type(e) in OPERATION_END:  # R2: the operation ends at once
            t = next_state(t, OPERATION_END[type(e)](e.robot), model)
        elif type(e) is Enter:  # R3: the move ends at once
            t = next_state(t, Arrive(e.robot), model)
        result.append((e, ignore_battery(t, model.capacity)))
    return result
