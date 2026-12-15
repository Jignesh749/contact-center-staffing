import numpy as np
import pandas as pd

from staffing.core import N_INT, coverage, erlang_c, forecast, history, required_agents, schedule, service_level


def test_erlang_c_textbook_value():
    # 10 agents, 8 Erlangs -> P(wait) ~ 0.409 (standard Erlang C table)
    assert abs(erlang_c(10, 8.0) - 0.409) < 0.005


def test_service_level_rises_with_agents():
    assert service_level(12, 100, 300, 20) < service_level(20, 100, 300, 20)


def test_required_agents_meets_target_before_shrinkage():
    n = required_agents(100, 300, 0.8, 20, shrinkage=0.0)
    assert service_level(n, 100, 300, 20) >= 0.8 > service_level(n - 1, 100, 300, 20)


def test_forecast_shape():
    f = forecast(history(12))
    assert len(f) == 7 * N_INT and (f.calls_fcst >= 0).all()
    mon, sun = f[f.day == 0].calls_fcst.sum(), f[f.day == 6].calls_fcst.sum()
    assert mon > 2 * sun


def test_schedule_covers_every_interval():
    req = pd.DataFrame([{"day": d, "interval": i, "required": 3 + (i % 5)} for d in range(7) for i in range(N_INT)])
    cov = coverage(schedule(req))
    need = req.pivot(index="day", columns="interval", values="required").to_numpy()
    assert (cov >= need).all()
