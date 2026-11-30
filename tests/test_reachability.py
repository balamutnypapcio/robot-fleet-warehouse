from dataclasses import replace

from fleet.events import Assign, Enter, Load
from fleet.state import Mode, Order, RobotState, SystemState
from verification.monitors import find_deadlock
from verification.reachability import (
    CAPACITY,
    can_finish,
    explore,
    ignore_battery,
    mini_instance,
    successors,
    trace,
)

P1, P2, D1 = (1, 3), (3, 3), (3, 0)
C1, C2, K1, K2 = (1, 0), (2, 0), (0, 1), (0, 2)

ORDER = Order(id=0, pickup=P1, delivery=D1, created_at=0.0)


def test_mini_instance_robots_start_at_home():
    _, s0 = mini_instance(n_robots=3, n_orders=2)
    assert [r.held for r in s0.robots] == [(C1,), (C2,), (K1,)]
    assert all(r.mode is Mode.IDLE and r.battery == CAPACITY for r in s0.robots)


def test_mini_instance_orders_alternatee_pickups():
    _, s0 = mini_instance(n_robots=4, n_orders=3)
    assert [(o.id, o.pickup, o.delivery) for o in s0.queue] == [
        (0, P1, D1),
        (1, P2, D1),
        (2, P1, D1),
    ]


def test_ignore_battery_fills_every_battery():
    _, s0 = mini_instance(n_robots=2, n_orders=0)
    weak = replace(s0, robots=tuple(replace(r, battery=5) for r in s0.robots))
    assert ignore_battery(weak, CAPACITY) == s0


def robot(cell, mode, order=None, goal=None):
    return RobotState(held=(cell,), mode=mode, battery=CAPACITY, order=order, goal=goal)


def test_in_s0_only_assign_is_possible():
    model, s0 = mini_instance(n_robots=4, n_orders=2)
    events = [e for e, _ in successors(s0, model, use_safe=True)]
    assert len(events) == 8  # 4 robots x 2 orders
    assert all(type(e) is Assign for e in events)


def test_loading_ends_at_once():
    model, _ = mini_instance(n_robots=1, n_orders=0)
    s = SystemState(robots=(robot(P1, Mode.TO_PICK, order=ORDER),))
    [(e, t)] = successors(s, model, use_safe=True)
    assert e == Load(0)
    assert t.robots[0].mode is Mode.LOADED


def test_a_move_ends_at_once():
    model, _ = mini_instance(n_robots=1, n_orders=0)
    s = SystemState(robots=(robot(K2, Mode.TO_PICK, order=ORDER, goal=P1),))
    [(e, t)] = successors(s, model, use_safe=True)
    assert e == Enter(0, (1, 2))
    assert t.robots[0].held == ((1, 2),)


# explore, trace and can_finish

# four robots next to the inner loop (2,2) -> (2,1) -> (3,1) -> (3,2): one move of robot 0
# into (2,1) closes the circle (the sanity check of experiments/monitor_runs.py)
NEAR_DEADLOCK = SystemState(
    robots=(
        robot((1, 1), Mode.TO_DROP, Order(3, P1, D1, 0.0), D1),
        robot((2, 2), Mode.TO_CHARGE, None, C2),
        robot((3, 1), Mode.TO_PICK, Order(2, P2, D1, 0.0), P2),
        robot((3, 2), Mode.TO_PICK, Order(1, P1, D1, 0.0), P1),
    )
)


def test_without_safe_the_shortest_trace_to_a_deadlock_is_found():
    model, _ = mini_instance(n_robots=4, n_orders=0)
    ex = explore(NEAR_DEADLOCK, model, use_safe=False, stop_at_deadlock=True)
    assert ex.deadlock is not None
    assert trace(ex, ex.deadlock) == [Enter(0, (2, 1))]
    assert find_deadlock(ex.states[ex.deadlock], model)


def test_trace_leads_from_s0_to_the_state():
    model, s0 = mini_instance(n_robots=3, n_orders=1)
    ex = explore(s0, model, use_safe=True)
    k = len(ex.states) - 1  # the state found last, the farthest one
    s = s0
    for e in trace(ex, k):
        s = dict(successors(s, model, use_safe=True))[e]
    assert s == ex.states[k]


def test_with_safe_the_small_instance_is_safe_and_can_always_finish():
    model, s0 = mini_instance(n_robots=3, n_orders=2)
    ex = explore(s0, model, use_safe=True)
    assert ex.collision is None
    assert ex.deadlock is None
    assert all(can_finish(ex, model, total_orders=2))


def test_a_deadlock_state_cannot_finish():
    model, _ = mini_instance(n_robots=4, n_orders=0)
    ex = explore(NEAR_DEADLOCK, model, use_safe=False)
    assert ex.deadlock is not None
    assert not can_finish(ex, model, total_orders=3)[ex.deadlock]
