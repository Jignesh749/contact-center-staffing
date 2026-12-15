"""Plan next week's staffing and compare with a flat 'same headcount all day' roster."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .core import DAYS, N_INT, coverage, forecast, history, required_agents, schedule, service_level


def evaluate(cov: np.ndarray, actual: pd.DataFrame, aht: float, target_s: float, shrinkage: float) -> dict:
    """Service level actually delivered on next week's real volumes (on-phone agents = scheduled x (1-shrinkage))."""
    a = actual.set_index(["day", "interval"]).calls
    answered_ok = total = 0.0
    below = 0
    for d in range(7):
        for i in range(N_INT):
            calls = a.get((d, i), 0)
            on_phone = int(math.floor(cov[d, i] * (1 - shrinkage)))
            sl = service_level(on_phone, calls, aht, target_s)
            answered_ok += sl * calls
            total += calls
            below += sl < 0.8
    return {"weekly_service_level": round(answered_ok / total, 3), "intervals_below_80pct": int(below),
            "agent_hours": float(cov.sum() / 2)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--aht", type=float, default=360, help="average handle time, seconds")
    ap.add_argument("--target-seconds", type=float, default=20)
    ap.add_argument("--sl", type=float, default=0.8)
    ap.add_argument("--shrinkage", type=float, default=0.30)
    ap.add_argument("--wage", type=float, default=30.0, help="loaded hourly cost, full-time")
    ap.add_argument("--out", default="reports")
    a = ap.parse_args(argv)

    hist = history(27)
    train, nxt = hist[hist.week < 26], hist[hist.week == 26]
    f = forecast(train)
    err = f.merge(nxt, on=["day", "interval"])
    wape = float((err.calls - err.calls_fcst).abs().sum() / err.calls.sum())
    f["required"] = [required_agents(c, a.aht, a.sl, a.target_seconds, a.shrinkage) for c in f.calls_fcst]

    sched = schedule(f, cost_ft_hour=a.wage, cost_pt_hour=a.wage * 0.9)
    planned = coverage(sched)

    # baseline: same number of agents all day, sized to the day's average requirement plus 10%
    flat = np.zeros_like(planned)
    for d in range(7):
        flat[d, :] = math.ceil(f[f.day == d].required.mean() * 1.1)

    res = {"interval_forecast_wape": round(wape, 3),
           "flat_roster": evaluate(flat, nxt, a.aht, a.target_seconds, a.shrinkage),
           "optimised_schedule": evaluate(planned, nxt, a.aht, a.target_seconds, a.shrinkage)}
    for k in ("flat_roster", "optimised_schedule"):
        res[k]["weekly_labour_cost"] = round(res[k]["agent_hours"] * a.wage)
    res["shift_mix"] = sched.assign(kind=sched["shift"].str[:3]).groupby("kind").agents.sum().to_dict()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    sched.to_csv(out / "schedule.csv", index=False)
    pd.DataFrame(planned, index=DAYS).to_csv(out / "agents_per_interval.csv")
    (out / "report.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
