# Week 1: data engineering and features

## Data-quality issues found and fixed
| Issue | Rows |
|---|---|
| raw rows | 45593 |
| rows with string nulls | 4225 |
| midnight rollovers fixed | 831 |
| dropped missing time or target | 1731 |
| negative coordinate rows | 156 |
| dropped outside india | 3509 |
| clean rows | 40353 |

Other fixes: `conditions ` prefix removed from weather, `Metropolitian` spelled correctly,
`(min) ` prefix removed from the target, rows outside India dropped after taking absolute values.

## A change to the spec's ETA formula
The spec sets `promised_eta_min = round(8 + 2.6 × distance_km + city_base)` and expects about 18%
SLA breaches. On this dataset that formula gives a mean delay of about -15 min and **1.3%**
breaches. The distance coefficient was changed to **0.6 min/km** (`ETA_MIN_PER_KM` in
`data/enrich.py`), which gives **17.8%**. Mentor sign-off is needed on this.

## Memory
44.1 MB (object strings, float64) → 7.8 MB,
**82% smaller**. Against pandas 3 default string types
(18.8 MB) the saving is smaller.
Pipeline run time: 15.0 s.

## Five insights
1. Festival orders breach 97.6% of the time against 16.2% otherwise.
2. Mean delay is highest in Fog weather (4.6 min) and lowest in Sunny (-2.5).
3. Breach rate is highest under Jam traffic (32.1%).
4. 5,931 synthetic tickets for 40,353 orders, weighted towards late and stormy orders by construction.
5. The data covers only Feb-Apr 2022, so monsoon behaviour cannot be evaluated.

| city_type | orders | mean delay (min) | breach rate |
|---|---|---|---|
| Metropolitan | 30220 | 3.2 | 20.6% |
| Semi-Urban | 141 | 18.0 | 97.2% |
| Urban | 8933 | -2.5 | 8.0% |
| unknown | 1059 | -1.6 | 10.1% |

| weather | orders | mean delay (min) | breach rate |
|---|---|---|---|
| Cloudy | 6747 | 4.5 | 26.9% |
| Fog | 6845 | 4.6 | 27.7% |
| Sandstorms | 6717 | 1.5 | 15.2% |
| Stormy | 6806 | 1.5 | 15.0% |
| Sunny | 6563 | -2.5 | 6.3% |
| Windy | 6675 | 1.7 | 15.5% |

## Leakage check
Rolling counts use `closed='left'`; rider speed uses `merge_asof(allow_exact_matches=False)`; claim
history uses tickets created before the order; restaurant prep-time history stops at the training
cut-off. `test_no_future_information_leaks_into_features` deletes the future and asserts past
features do not change. Kitchen notes are sampled from pickup lag, which is information from after
order time; treat any value they add as synthetic.

## Split
| split | from | to | rows |
|---|---|---|---|
| test | 2022-03-31 | 2022-04-06 | 6621 |
| train | 2022-02-11 | 2022-03-23 | 26948 |
| val | 2022-03-24 | 2022-03-30 | 6784 |

Customers, Gold status, tickets, kitchen notes, pings, restaurant attributes and order values are
**synthetic** (seed 42).
