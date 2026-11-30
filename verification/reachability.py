"""Exhaustive reachability analysis on the reduced instance (proposal Sec. 2.6), issue #12.

Starting from s0, a breadth-first search (BFS) applies every enabled event to every state it
finds, until no new states appear. This visits every reachable state, in every order of events
the real system could produce, not only the ones a policy would choose.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from fleet.guards import Model
from fleet.layout import load_layout
from fleet.routes import build_routes
from fleet.state import Order, SystemState, initial_state

LAYOUTS = Path(__file__).resolve().parents[1] / "layouts"
CAPACITY = 1000 # "battery ignored": far more than any route of mini layout requires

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

