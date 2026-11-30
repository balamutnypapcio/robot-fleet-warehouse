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

import argparse
import time
from dataclasses import dataclass, replace
from pathlib import Path

from fleet.events import (
    CONTROLLABLE,
    Arrive,
    Assign,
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
from fleet.layout import load_layout, render
from fleet.routes import build_routes
from fleet.safety import safe
from fleet.state import Order, SystemState, initial_state
from fleet.transitions import next_state
from sim.simulator import is_final
from verification.monitors import check_collision, find_deadlock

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


@dataclass
class Exploration:
    """Result of explore. States are numbered in BFS order: states[0] is s0."""

    states: list[SystemState]
    parent: list[tuple[int, Event] | None]  # how BFS first reached each state (None for s0)
    successors: list[list[int]]  # numbers of the next states of every expanded state
    deadlock: int | None  # the first state with a circular wait, the closest one to s0
    collision: int | None  # the first state in which two robots share a cell
    seconds: float


def explore(
    s0: SystemState, model: Model, use_safe: bool, stop_at_deadlock: bool = False
) -> Exploration:
    """BFS over every state reachable from s0.

    The list of states is also the BFS queue: state k is expanded when k reaches it, and new
    states are appended at the end. With stop_at_deadlock the search ends at the first deadlock.
    """
    start = time.perf_counter()
    number = {s0: 0}
    states = [s0]
    parent: list[tuple[int, Event] | None] = [None]
    succ = []
    deadlock = None
    collision = None
    k = 0
    while k < len(states):
        s = states[k]
        if collision is None and check_collision(s):
            collision = k
        if deadlock is None and find_deadlock(s, model):
            deadlock = k
            if stop_at_deadlock:
                break
        nxt = []
        for e, t in successors(s, model, use_safe):
            j = number.get(t)
            if j is None:
                j = len(states)
                number[t] = j
                states.append(t)
                parent.append((k, e))
            nxt.append(j)
        succ.append(nxt)
        k += 1
    return Exploration(states, parent, succ, deadlock, collision, time.perf_counter() - start)


def trace(ex: Exploration, k: int) -> list[Event]:
    """The events from s0 to state k, following the parents back (a shortest path)."""
    evets = []
    while ex.parent[k] is not None:
        k, e = ex.parent[k]
        evets.append(e)
    evets.reverse()
    return evets


def can_finish(ex: Exploration, model: Model, total_orders: int) -> list[bool]:
    """For every state, whether s_fin can still be reached from it (BFS backwards from s_fin)."""
    before: list[list[int]] = [[] for _ in ex.states]
    for k, nxt in enumerate(ex.successors):
        for j in nxt:
            before[j].append(k)
    ok = [is_final(s, total_orders, model) for s in ex.states]
    queue = [k for k in range(len(ok)) if ok[k]]
    i = 0
    while i < len(queue):
        for k in before[queue[i]]:
            if not ok[k]:
                ok[k] = True
                queue.append(k)
        i += 1
    return ok


def describe(e: Event) -> str:
    """Short text of an event for the printed trace."""
    match e:
        case Assign(robot=i, order=o):
            return f"assign   robot {i} <- order {o.id} ({o.pickup} -> {o.delivery})"
        case Dispatch(robot=i, goal=g):
            return f"dispatch robot {i} -> goal {g}"
        case Enter(robot=i, cell=v):
            return f"move     robot {i} -> {v}"
        case _:
            return f"{type(e).__name__.lower():8} robot {e.robot}"


def picture(s: SystemState, model: Model) -> str:
    """The layout with robot numbers R0, R1, ... on the cells they hold."""
    robots = {r.held[0]: f"R{i}" for i, r in enumerate(s.robots)}
    return render(model.layout, robots)


def without_safe(n_robots: int, n_orders: int) -> None:
    model, s0 = mini_instance(n_robots, n_orders)
    print(f"1) Without safe(): BFS until the first deadlock ({n_robots} robots, {n_orders} orders)")
    ex = explore(s0, model, use_safe=False, stop_at_deadlock=True)
    print(f"   {len(ex.states)} states found in {ex.seconds:.1f} s")
    if ex.deadlock is None:
        print("   no deadlock is reachable")
        return
    events = trace(ex, ex.deadlock)
    print(f"   deadlock reached after {len(events)} events (shortest counterexample):")
    for n, e in enumerate(events, start=1):
        print(f"   {n:4}. {describe(e)}")
    dead = ex.states[ex.deadlock]
    print("   " + find_deadlock(dead, model)[0].message)
    print(picture(dead, model))


def with_safe(n_robots: int, n_orders: int) -> bool:
    model, s0 = mini_instance(n_robots, n_orders)
    print(f"\n2) With safe(): every reachable state ({n_robots} robots, {n_orders} orders)")
    ex = explore(s0, model, use_safe=True)
    edges = sum(len(nxt) for nxt in ex.successors)
    print(f"   {len(ex.states)} states, {edges} transitions, {ex.seconds:.1f} s")
    start = time.perf_counter()
    stuck = can_finish(ex, model, n_orders).count(False)
    print(f"   collision state reachable:          {'YES' if ex.collision is not None else 'no'}")
    print(f"   deadlock state reachable:           {'YES' if ex.deadlock is not None else 'no'}")
    print(f"   states from which s_fin is lost:    {stuck}  ({time.perf_counter() - start:.1f} s)")
    return ex.collision is None and ex.deadlock is None and stuck == 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--robots", type=int, default=4, help="1 to 4 robots")
    parser.add_argument("--orders", type=int, default=4, help="size of the batch of orders")
    args = parser.parse_args()
    without_safe(args.robots, args.orders)
    ok = with_safe(args.robots, args.orders)
    print("\nresult: " + ("OK, safe() keeps the system safe and non-blocking" if ok else "FAILED"))


if __name__ == "__main__":
    main()
