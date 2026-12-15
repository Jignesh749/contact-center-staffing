# Contact-Centre Staffing: Forecast → Erlang C → Shift Schedule

Plans next week's agent schedule for a customer contact centre. It forecasts calls for every half hour, works out how many agents each half hour needs to answer **80% of calls within 20 seconds**, and builds the cheapest mix of full-time and part-time shifts that covers it. It then checks the plan against the calls that actually arrived.

## The problem

Labour is 60–70% of a contact centre's cost. Too few agents and callers wait, abandon and complain. Too many and the centre pays people to wait for the phone. Calls follow a strong pattern (Monday mornings are brutal, Sunday evenings are quiet), but many centres still roster roughly the same headcount all day. This is the classic workforce-management problem banks, telecoms, utilities and government service lines solve every week.

## Pipeline

| Step | Method |
|---|---|
| Forecast | 8-week average per weekday × half hour, scaled by recent growth. Simple, explainable, and a strong baseline for interval volumes |
| Staffing | **Erlang C** queueing model: the fewest agents per interval so ≥80% of calls are answered in 20 s at a 6-minute average handle time, grossed up for 30% shrinkage (breaks, training, absence) |
| Scheduling | **Integer program** (SciPy MILP/HiGHS) per day: how many agents start each 8-hour full-time or 4-hour part-time shift on any half hour, to cover every interval at minimum cost, with part-time hours capped at 35% |
| Check | Delivered service level on *next week's actual* calls (with forecast error and randomness) |

## Results (one week, 08:00–20:00, ~6,100 calls)

| | Flat roster (same headcount all day) | **Optimised schedule** |
|---|---|---|
| Weekly service level (calls answered ≤ 20 s) | 66% | **82%** |
| Half-hours missing the 80% target (of 168) | 59 | 45 |
| Agent hours | 1,440 | **1,380** |
| Weekly labour cost (at $30/h) | $43,200 | **$41,400** |

**Better service for less money.** Hours move from quiet afternoons and weekends to Monday mornings and the after-lunch peak. Part-time shifts cover the humps.

What still misses: 45 half-hours fall below target, almost all at peaks where actual calls exceeded the forecast (interval forecast error is 14% WAPE, typical at this granularity). The usual fixes are a small peak buffer, intraday re-forecasting, and a pool of agents who can be moved from back-office work at short notice. All three slot into this pipeline.

Outputs: `reports/schedule.csv` (shifts and headcount per day) and `reports/agents_per_interval.csv` (coverage grid).

## Run it

```bash
pip install -e ".[dev]"
contact-center-staffing --aht 360 --sl 0.8 --target-seconds 20 --shrinkage 0.3
pytest -q
```

## Tech

Python · pandas · Erlang C queueing · SciPy `milp` (HiGHS integer programming) · pytest · GitHub Actions
