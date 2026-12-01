"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Scale on the work that is waiting, not on CPU.

    demand (tasks/s) = what was served last second + the backlog cleared within DRAIN_S
    need             = ceil(HEADROOM * demand / capacity per worker)
    The return value is the TOTAL wanted (ready + starting), so workers already starting
    are counted once, not twice. Scale-down only to the highest need of the last
    DOWN_WINDOW_S seconds, so a short dip does not make us pay the cold start again.
    """
    HEADROOM, DRAIN_S, DOWN_WINDOW_S = 1.2, 2, 15
    demand = obs.running + obs.waiting / DRAIN_S
    need = math.ceil(HEADROOM * demand / obs.capacity) if demand > 0 else MIN_WORKERS
    current = obs.ready + obs.starting
    hist = mem.setdefault("needs", [])
    hist.append((obs.t, need))
    mem["needs"] = hist = [(t, n) for t, n in hist if obs.t - t <= DOWN_WINDOW_S]
    if need < current:
        need = max(n for _, n in hist)
    return need


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
