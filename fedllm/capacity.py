"""Offline capacity replay. A forecast ranks work but never authorizes a placement."""

from itertools import product
from statistics import median

import numpy as np

from .schedule_replay import replay

POLICIES = ("fixed", "compute_only", "remaining", "joint", "no_gpu", "no_checkpoint", "no_network")
OMIT = {"no_gpu": 0, "no_checkpoint": 1, "no_network": 2}


def validate(jobs, windows):
    if not jobs or not windows or not windows[0]:
        raise ValueError("Nonempty jobs, windows and sites required")
    names = set()
    for job in jobs:
        name = job["name"]
        if (not isinstance(name, str) or not name or name in names or type(job["rounds"]) is not int
                or job["rounds"] <= 0 or type(job["release_window"]) is not int or job["release_window"] < 0):
            raise ValueError("Invalid or repeated job")
        names.add(name)
    for capacity in [*windows, *(job["demand"] for job in jobs)]:
        if (len(capacity) != len(windows[0]) or any(len(row) != 3 for row in capacity)
                or any(type(n) is not int or n < 0 or n >= 2**50 for row in capacity for n in row)):
            raise ValueError("Expected three nonnegative integer quotas per site")


def schedule(jobs, actual, forecast, policy="joint"):
    """Use advertised future slots for ranking and only current observed quotas for admission."""
    validate(jobs, actual)
    validate(jobs, forecast)
    if policy not in POLICIES or len(actual) != len(forecast):
        raise ValueError("Unsupported policy or horizon")
    if policy in ("fixed", "compute_only"):
        return replay(jobs, actual, policy)
    if policy == "remaining":
        return replay(jobs, actual, lambda w, j, r: r)
    # One pass over the forecast per job. No search over subsets of jobs or sites.
    active = [axis for axis in range(3) if axis != OMIT.get(policy)]
    capacity = np.asarray(forecast, dtype=np.int64)[:, :, active]
    future = {}
    for job in jobs:
        required = np.asarray(job["demand"], dtype=np.int64)[:, active]
        feasible = (capacity >= required).all(axis=(1, 2))
        future[job["name"]] = feasible[::-1].cumsum()[::-1] - feasible

    def priority(window, job, remaining):
        slack = int(future[job["name"]][window]) - (remaining - 1)
        # Preserve stable input order after ties. Allow unexpected extra capacity
        # to rescue a forecast shortfall, after jobs that can still finish.
        return (slack < 0, abs(slack), remaining)

    return replay(jobs, actual, priority)


def verify(jobs, windows, result):
    """Reconstruct a full trace without relying on the planner's remaining-capacity state."""
    validate(jobs, windows)
    by_name = {job["name"]: job for job in jobs}
    count = {name: 0 for name in by_name}
    last = {name: -1 for name in by_name}
    used = [[[0, 0, 0] for _ in window] for window in windows]
    finished = {}
    previous = -1
    for item in result["placements"]:
        name, w = item["job"], item["window"]
        if (name not in by_name or type(w) is not int or not previous <= w < len(windows)
                or not by_name[name]["release_window"] <= w or w <= last[name]
                or type(item["round"]) is not int or not item["round"] == count[name]+1 <= by_name[name]["rounds"]):
            raise ValueError("Unknown, repeated, premature or out-of-order placement")
        last[name] = previous = w
        for s, demand in enumerate(by_name[name]["demand"]):
            for axis, amount in enumerate(demand):
                used[w][s][axis] += amount
                if used[w][s][axis] > windows[w][s][axis]:
                    raise ValueError("An observed site quota was exceeded")
        count[name] += 1
        if count[name] == by_name[name]["rounds"]:
            finished[name] = w + 1
    delays = [time - by_name[name]["release_window"] for name, time in finished.items()]
    pending = {name: job["rounds"] - count[name] for name, job in by_name.items()}
    if (result["unscheduled_rounds"] != pending or result["completion_window"] != finished
            or result["total"] != len(jobs) or result["completed"] != len(finished)
            or result["rounds_scheduled"] != sum(count.values())
            or result["median_completion_windows"] != (median(delays) if delays else None)):
        raise ValueError("Completion totals or latency did not reconcile")
    return sum(count[name] for name in count if pending[name])


def offline_bound(jobs, actual):
    """Exact hindsight completion ceiling for small fixtures. Never use for dispatch."""
    validate(jobs, actual)
    if len(jobs) > 6 or any(job["rounds"] > 5 for job in jobs):
        raise ValueError("The exact reference is limited to small test cases")
    shape = tuple(job["rounds"]+1 for job in jobs)
    reachable = np.zeros(shape, dtype=bool)
    reachable[(0,) * len(jobs)] = True
    actions = []
    for choice in product((0, 1), repeat=len(jobs)):
        required = [job for on, job in zip(choice, jobs, strict=True) if on]
        if not required:
            continue
        demand = np.sum([j["demand"] for j in required], axis=0)
        opening = max(j["release_window"] for j in required)
        before = tuple(slice(None, -1) if on else slice(None) for on in choice)
        after = tuple(slice(1, None) if on else slice(None) for on in choice)
        actions.append((opening, demand, before, after))
    for w, limits in enumerate(np.asarray(actual)):
        updated = reachable.copy()
        for opening, cost, before, after in actions:
            if w >= opening and (cost <= limits).all():
                updated[after] |= reachable[before]
        reachable = updated
    indices = np.argwhere(reachable)
    return int((indices == np.asarray(shape) - 1).sum(1).max())


def lookahead(jobs, actual, forecast, *, ignore=None):
    """Plan a small queue using future forecasts, observing real capacity one window at a time.

    The value table uses advertised capacities only. At dispatch choose the best
    feasible combination using the observed *current* limits and that table.
    Large queues fall back to the linear scan of future opportunities.
    """
    validate(jobs, actual)
    validate(jobs, forecast)
    if len(actual) != len(forecast) or (ignore is not None and ignore not in OMIT):
        raise ValueError("Mismatched calendars or unsupported forecast ablation")
    n, horizon = len(jobs), len(actual)
    if n > 4 or horizon > 8 or any(j["rounds"] > 4 for j in jobs):
        return schedule(jobs, actual, forecast, ignore or "joint")

    limits = np.array([job["rounds"] for job in jobs])
    shape = tuple(limits + 1)
    states = np.indices(shape).reshape(n, -1).T
    # With exact objective ties np.argmax chooses the first action in input order.
    actions = np.array(list(product((1, 0), repeat=n)))
    demand = np.tensordot(actions, np.asarray([j["demand"] for j in jobs]), axes=1)
    next_progress = states[:, None, :] + actions
    valid = (next_progress <= limits).all(axis=2)
    next_ids = np.ravel_multi_index(next_progress.transpose(2, 0, 1), shape, mode="clip")
    completed = ((next_progress == limits) & (actions == 1)).astype(np.int64)
    # Priorities are completion count, total delay of completed jobs, then fewer partial rounds.
    bonus = n * horizon + 1
    scale = int(limits.sum()) + 1
    release = np.array([min(j["release_window"], horizon) for j in jobs])
    spent = actions.sum(axis=1)
    opening = (actions * release).max(axis=1)
    active = [i for i in range(3) if i != OMIT.get(ignore)]
    values = np.zeros((horizon + 1, len(states)), dtype=np.int64)

    def reward(w):
        return (bonus - (w + 1 - release)) * scale

    for w in reversed(range(horizon)):
        fits = (demand[:, :, active] <= np.asarray(forecast[w])[:, active]).all(axis=(1, 2))
        allowed = valid & fits & (opening <= w)
        credit = completed @ reward(w) - spent + values[w + 1, next_ids]
        values[w] = np.where(allowed, credit, -1).max(axis=1)

    state, placements, finish = 0, [], {}
    for w, quotas in enumerate(actual):
        fits = (demand <= np.asarray(quotas)).all(axis=(1, 2))
        allowed = valid[state] & fits & (opening <= w)
        credit = completed[state] @ reward(w) - spent + values[w + 1, next_ids[state]]
        choice = int(np.where(allowed, credit, -1).argmax())
        state = int(next_ids[state, choice])
        for i in np.flatnonzero(actions[choice]):
            job, r = jobs[i], int(states[state, i])
            placements.append({"job": job["name"], "round": r, "window": w})
            if r == job["rounds"]:
                finish[job["name"]] = w + 1
    delays = [finish[j["name"]] - j["release_window"] for j in jobs if j["name"] in finish]
    pending = {j["name"]: j["rounds"] - int(states[state, i]) for i, j in enumerate(jobs)}
    result = {"completed": len(finish), "total": n, "rounds_scheduled": len(placements),
              "median_completion_windows": median(delays) if delays else None, "completion_window": finish,
              "unscheduled_rounds": pending, "placements": placements}
    verify(jobs, actual, result)
    return result
