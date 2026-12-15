"""Call forecasting, Erlang C staffing and shift scheduling for one week."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

INTERVAL_MIN = 30
OPEN_H, CLOSE_H = 8, 20          # 08:00-20:00, 24 half-hour intervals
N_INT = (CLOSE_H - OPEN_H) * 60 // INTERVAL_MIN
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


# --------------------------------------------------------------------------- data + forecast
def history(weeks: int = 26, seed: int = 5) -> pd.DataFrame:
    """Half-hourly call arrivals: Monday-heavy, a late-morning and an after-lunch hump, lighter weekends,
    a slow upward trend and Poisson noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(N_INT)
    intraday = 0.6 + 0.7 * np.exp(-((t - 5) / 3.5) ** 2) + 0.5 * np.exp(-((t - 12) / 3) ** 2) - 0.25 * (t > 18)
    daymult = np.array([1.35, 1.15, 1.05, 1.0, 0.95, 0.55, 0.40])
    rows = []
    for w in range(weeks):
        for d in range(7):
            lam = 42 * intraday * daymult[d] * (1 + 0.004 * w)
            for i, c in enumerate(rng.poisson(lam)):
                rows.append({"week": w, "day": d, "interval": i, "calls": int(c)})
    return pd.DataFrame(rows)


def forecast(hist: pd.DataFrame, lookback: int = 8) -> pd.DataFrame:
    """Recent-weeks average per (day, interval), scaled by the recent trend. Simple, explainable,
    and hard to beat for interval call volumes."""
    last = hist.week.max()
    recent = hist[hist.week > last - lookback]
    base = recent.groupby(["day", "interval"]).calls.mean()
    weekly = hist.groupby("week").calls.sum()
    growth = (weekly.iloc[-4:].mean() / weekly.iloc[-lookback:-4].mean()) ** (1 / 4)
    f = (base * growth ** ((lookback + 1) / 2)).rename("calls_fcst").reset_index()
    return f


# --------------------------------------------------------------------------- Erlang C
def erlang_c(agents: int, load: float) -> float:
    """Probability a caller has to wait (Erlang C). load = arrival rate x handle time (Erlangs)."""
    if agents <= load:
        return 1.0
    s = sum(load ** k / math.factorial(k) for k in range(agents))
    top = load ** agents / math.factorial(agents) * agents / (agents - load)
    return top / (s + top)


def service_level(agents: int, calls: float, aht_s: float, target_s: float) -> float:
    """Share of calls answered within target_s seconds."""
    if calls <= 0:
        return 1.0
    load = calls * aht_s / (INTERVAL_MIN * 60)
    if agents <= load:
        return 0.0
    return 1 - erlang_c(agents, load) * math.exp(-(agents - load) * target_s / aht_s)


def required_agents(calls: float, aht_s: float, sl_target: float = 0.8, target_s: float = 20, shrinkage: float = 0.3) -> int:
    """Fewest agents on the phones meeting the service level, grossed up for shrinkage
    (breaks, coaching, absence), the agents scheduled but not taking calls."""
    if calls <= 0:
        return 0
    n = max(1, math.ceil(calls * aht_s / (INTERVAL_MIN * 60)))
    while service_level(n, calls, aht_s, target_s) < sl_target:
        n += 1
    return math.ceil(n / (1 - shrinkage))


# --------------------------------------------------------------------------- scheduling
def shift_templates() -> list[tuple[str, int, int]]:
    """(name, start interval, length in intervals): full-time 8h shifts and part-time 4h shifts
    starting on any half hour that fits inside opening hours."""
    out = []
    for length, name in ((16, "FT8"), (8, "PT4")):
        for s in range(0, N_INT - length + 1):
            out.append((f"{name}@{OPEN_H + s // 2:02d}:{(s % 2) * 30:02d}", s, length))
    return out


def schedule(req: pd.DataFrame, cost_ft_hour: float = 30.0, cost_pt_hour: float = 27.0, max_pt_share: float = 0.35) -> pd.DataFrame:
    """Integer program per day: choose how many agents start each shift template so every
    interval's requirement is covered at minimum labour cost, with a cap on part-time hours."""
    templates = shift_templates()
    hours = np.array([L / 2 for _, _, L in templates])
    is_pt = np.array([n.startswith("PT") for n, _, _ in templates])
    cost = hours * np.where(is_pt, cost_pt_hour, cost_ft_hour)
    # cover[i, j] = 1 if template j is on shift during interval i
    cover = np.array([[1.0 if s <= i < s + L else 0.0 for _, s, L in templates] for i in range(N_INT)])
    # part-time hours <= share x total hours   <=>   (is_pt - share) . hours . x <= 0
    pt_row = ((is_pt.astype(float) - max_pt_share) * hours)[None, :]
    rows = []
    for d in range(7):
        need = req[req.day == d].set_index("interval").required.reindex(range(N_INT), fill_value=0).to_numpy(float)
        res = milp(cost, integrality=np.ones(len(templates)), bounds=Bounds(0, np.inf),
                   constraints=[LinearConstraint(cover, lb=need, ub=np.inf), LinearConstraint(pt_row, lb=-np.inf, ub=0)])
        if not res.success:
            raise RuntimeError(f"scheduling failed for {DAYS[d]}: {res.message}")
        for (n, s, L), k in zip(templates, np.round(res.x).astype(int)):
            if k:
                rows.append({"day": DAYS[d], "shift": n, "start_interval": s, "length": L, "agents": int(k)})
    return pd.DataFrame(rows)


def coverage(sched: pd.DataFrame) -> np.ndarray:
    cov = np.zeros((7, N_INT), dtype=int)
    for r in sched.itertuples():
        cov[DAYS.index(r.day), r.start_interval:r.start_interval + r.length] += r.agents
    return cov
