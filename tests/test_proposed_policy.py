import dataclasses
from pathlib import Path

import pytest

from fleet.events import Assign, Dispatch
from fleet.guards import Model
from fleet.layout import load_layout
from fleet.routes import build_routes
from fleet.state import Mode, Order, RobotState, SystemState
from fleet.supervisor import ProposedPolicy, Supervisor
from sim.scenario import load_scenario, run_scenario

ROOT = Path(__file__).resolve().parents[1]

#   .   P1  #   P2
#   K2  v   +<v <
#   K1  >   +>  ^
#   .   C1  C2  D1
K1, K2 = (0, 1), (0, 2)
C1, C2 = (1, 0), (2, 0)
P1, D1 = (1, 3), (3, 0)
ORDER = Order(id=1, pickup=P1, delivery=D1, created_at=0.0)


def idle(cell, battery=300):
    return RobotState(held=(cell,), mode=Mode.IDLE, battery=battery)


@pytest.fixture(scope="module")
def model():
    layout = load_layout(ROOT / "layouts" / "mini.yaml")
    return Model(layout=layout, routes=build_routes(layout), q_max=20, b_res=3, capacity=400)


def choose(policy, s, model):
    return policy.choose(s, Supervisor(model, policy).candidates(s), model)


def test_r3_assigns_the_order_to_the_nearest_robot(model):
    # robot 0 on C2 is far from P1, robot 1 on K2 is next to it
    s = SystemState(robots=(idle(C2), idle(K2)), queue=(ORDER,))
    assert model.routes.delta(K2, P1) < model.routes.delta(C2, P1)
    policy = ProposedPolicy(b_low=50, b_opp=0, seed=1)
    assert choose(policy, s, model) == Assign(1, ORDER)


def test_r3_skips_robots_below_b_low(model):
    s = SystemState(robots=(idle(C2), idle(K2, battery=40)), queue=(ORDER,))
    policy = ProposedPolicy(b_low=50, b_opp=0, seed=1)
    assert choose(policy, s, model) == Assign(0, ORDER)


def test_r4_sends_an_idle_robot_below_b_opp_to_a_charger(model):
    s = SystemState(robots=(idle(K1, battery=150),))
    policy = ProposedPolicy(b_low=50, b_opp=200, seed=1)
    e = choose(policy, s, model)
    assert type(e) is Dispatch and e.robot == 0 and e.goal in (C1, C2)


@pytest.mark.parametrize(
    ("battery", "r4"), [(250, True), (150, False)], ids=["above b_opp", "R4 off"]
)
def test_without_r4_an_idle_robot_on_parking_stays(model, battery, r4):
    s = SystemState(robots=(idle(K1, battery=battery),))
    policy = ProposedPolicy(b_low=50, b_opp=200, seed=1, r4=r4)
    assert choose(policy, s, model) is None


def test_a_robot_on_a_charger_is_not_sent_to_another_one(model):
    s = SystemState(robots=(idle(C1, battery=150),))
    policy = ProposedPolicy(b_low=50, b_opp=200, seed=1)
    assert choose(policy, s, model) is None


def test_scenario_file_selects_the_policy():
    sc = load_scenario(ROOT / "scenarios" / "default.yaml")
    assert (sc.policy, sc.b_opp) == ("baseline", 200)


def test_proposed_policy_finishes_a_batch():
    sc = load_scenario(ROOT / "scenarios" / "default.yaml")
    sc = dataclasses.replace(sc, mode="batch", orders=8, policy="proposed")
    result, _ = run_scenario(sc)
    assert result.finished
    assert result.state.delivered == 8
