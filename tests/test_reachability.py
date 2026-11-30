from dataclasses import replace

from fleet.events import Assign, Enter, Load
from fleet.state import Mode, Order, RobotState, SystemState
from verification.reachability import CAPACITY, ignore_battery, mini_instance, successors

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
