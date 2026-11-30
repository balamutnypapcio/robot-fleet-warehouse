from dataclasses import replace

from fleet.state import Mode
from verification.reachability import CAPACITY, ignore_battery, mini_instance

P1, P2, D1 = (1, 3), (3, 3), (3, 0)
C1, C2, K1, K2 = (1, 0), (2, 0), (0, 1), (0, 2)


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
