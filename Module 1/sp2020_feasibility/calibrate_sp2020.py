#!/usr/bin/env python3
"""
Feasibility study: processing times for sp2020.csv (device repair, no resource column) by
calibration through simulation (Fracca et al., CAiSE 2022), with an assumed anonymous pool.
Standalone; it does not touch the Modules 1-3 pipeline.

Mined from the log (step 0):
  deadline   REPAIR_IN_TIME_5D == (InDelivery - DeviceReceived <= 5 calendar days), 100% agreement
  arrivals   the DeviceReceived timestamps of the log, replayed (thinned by the volume scale)
  routing    the case's own path: with a quote (Transmission in the window) or without
  customer   the case's own wait from Transmission to Approved (no worker), replayed
  calendar   workshop events Mon-Sat, 7-16 h (5%-95% of the hours)

Structure (step 1, assumption):
  without quote   received -> [repair, pool A] -> InDelivery
  with quote      received -> [diagnosis, pool A] -> Transmission -> customer approves (replayed)
                  -> [repair, pool B] -> InDelivery
  pools A and B: 3 anonymous workers each, FIFO, same processing time for every worker; the
  processing time per task is lognormal with coefficient of variation 1 (assumption).

Step 2: starting guess = p10 of the observed task times.
Step 3: per volume scale, the mean processing time of each task is searched so that the
  simulated task times match the log's quantiles (pool A on the cases without a quote, pool B
  on the approval-to-delivery time of the quoted cases; separate pools, so the two fits do not
  interact).
Step 4: validation of the calibrated model against the log: received -> InDelivery per path,
  received -> Transmission, share in time (5 days), utilisation.

  python3 calibrate_sp2020.py            # writes calibration.json and calibration.md next to it
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import simpy

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, '..', '..', 'Event Logs', 'sp2020.csv')
WORKERS = 3
CV = 1.0
DAY_START, DAY_END, WORKDAYS = 7, 16, {0, 1, 2, 3, 4, 5}
WARMUP_D = 30                       # targets and results from 30 days after the first arrival
SCALES = (1.0, 0.5, 0.25, 0.1)
QS = (0.1, 0.25, 0.5, 0.75, 0.9)
SEEDS = (0, 1, 2)


# ------------------------------------------------------------------------- data
def load():
    d = pd.read_csv(LOG, sep=';')
    d['t'] = pd.to_datetime(d.TIMESTAMP.str[:19])
    d = d[d.t >= '2018-01-01']
    F = d.pivot_table(index='CASE_ID', columns='ACTIVITY', values='t', aggfunc='min')
    F = F[F.DeviceReceived.notna() & F.InDelivery.notna()].copy()
    F['ok'] = d.groupby('CASE_ID').REPAIR_IN_TIME_5D.first().astype(bool)
    rec, deliv = F.DeviceReceived, F.InDelivery
    inwin = lambda a: F[a].notna() & (F[a] >= rec) & (F[a].dt.normalize() <= deliv)
    F['quote'] = inwin('Transmission') & inwin('Approved') & (F.Approved >= F.Transmission)
    F['approval_h'] = np.where(F.quote, (F.Approved - F.Transmission).dt.total_seconds() / 3600, np.nan)
    F['days'] = (deliv.dt.normalize() - rec.dt.normalize()).dt.days       # InDelivery is date-only
    F['to_tr_h'] = np.where(F.quote, (F.Transmission - rec).dt.total_seconds() / 3600, np.nan)
    F['appr_to_deliv_d'] = np.where(F.quote, (deliv.dt.normalize() - F.Approved.dt.normalize()).dt.days, np.nan)
    F = F[F.days >= 0].sort_values('DeviceReceived')
    t0 = F.DeviceReceived.min()
    F['arr_h'] = (F.DeviceReceived - t0).dt.total_seconds() / 3600
    F['measured'] = F.arr_h >= WARMUP_D * 24
    return F, t0


def targets(F):
    m = F[F.measured]
    nq, q = m[~m.quote], m[m.quote]
    return {'no_quote_days': nq.days.quantile(QS).tolist(),
            'quote_to_transmission_h': q.to_tr_h.quantile(QS).tolist(),
            'quote_approved_to_delivery_d': q.appr_to_deliv_d.quantile(QS).tolist(),
            'quote_days': q.days.quantile(QS).tolist(),
            'in_time': {'all': float(m.ok.mean()), 'no_quote': float(nq.ok.mean()), 'quote': float(q.ok.mean())},
            'cases': int(len(m)), 'quote_share': float(m.quote.mean())}


# ------------------------------------------------------------------- simulation
def next_open(t):
    """Earliest working time >= t (hours since t0, t0 = the first arrival's calendar origin)."""
    while True:
        day, h = divmod(t, 24.0)
        if (CAL0_WD + int(day)) % 7 in WORKDAYS:
            if h < DAY_START:
                return day * 24 + DAY_START
            if h < DAY_END:
                return t
        t = (day + 1) * 24


def work(env, hours):
    """Spend `hours` of working time (pauses outside the calendar)."""
    left = hours
    while left > 1e-9:
        s = next_open(env.now)
        if s > env.now:
            yield env.timeout(s - env.now)
        day = int(env.now // 24)
        end_today = day * 24 + DAY_END
        step = min(left, end_today - env.now)
        yield env.timeout(step)
        left -= step


def simulate(F, scale, mean_a, mean_b, seed):
    rng = np.random.default_rng(seed)
    cases = F[rng.uniform(size=len(F)) < scale] if scale < 1 else F
    sig = np.sqrt(np.log(1 + CV ** 2))
    draw = lambda mean: rng.lognormal(np.log(mean) - sig ** 2 / 2, sig)
    env = simpy.Environment()
    A, B = simpy.Resource(env, WORKERS), simpy.Resource(env, WORKERS)
    busy = {'A': 0.0, 'B': 0.0}
    out = []

    def case(row):
        rec = env.now
        with A.request() as r:
            yield r
            p = draw(mean_a); busy['A'] += p
            yield from work(env, p)
        t_a = env.now
        if row.quote:
            yield env.timeout(row.approval_h)
            t_appr = env.now
            with B.request() as r:
                yield r
                p = draw(mean_b); busy['B'] += p
                yield from work(env, p)
        else:
            t_appr = np.nan
        done = env.now
        out.append((row.arr_h, bool(row.quote), rec, t_a, t_appr, done))

    def source():
        for row in cases.itertuples():
            if row.arr_h > env.now:
                yield env.timeout(row.arr_h - env.now)
            env.process(case(row))
    env.process(source())
    env.run()
    R = pd.DataFrame(out, columns=['arr_h', 'quote', 'rec', 't_a', 't_appr', 'done'])
    day = lambda h: np.floor((h + CAL0_H) / 24)
    R['days'] = day(R.done) - day(R.rec)
    R['to_tr_h'] = np.where(R.quote, R.t_a - R.rec, np.nan)
    R['appr_to_deliv_d'] = np.where(R.quote, day(R.done) - day(R.t_appr), np.nan)
    R['ok'] = R.days <= 5
    R = R[R.arr_h >= WARMUP_D * 24]
    span_work_h = sum(1 for d in range(int(F.arr_h.max() // 24) + 1) if (CAL0_WD + d) % 7 in WORKDAYS) * (DAY_END - DAY_START)
    util = {k: v / (WORKERS * span_work_h) for k, v in busy.items()}
    return R, util


def quant(x):
    return np.nanquantile(np.asarray(x, float), QS).tolist()


def err(sim_q, log_q):
    """Mean absolute error between quantiles, relative to the log's median (+1 to avoid 0)."""
    s, l = np.array(sim_q), np.array(log_q)
    return float(np.mean(np.abs(s - l)) / (abs(l[2]) + 1))


def fit_task(F, scale, which, T, guess, other):
    """1-D search of a task's mean processing time (hours) on a log grid around the guess."""
    grid = guess * np.exp(np.linspace(np.log(0.05), np.log(400), 33))
    best = None
    for m in grid:
        mean_a, mean_b = (m, other) if which == 'A' else (other, m)
        es = []
        for s in SEEDS[:1]:
            R, util = simulate(F, scale, mean_a, mean_b, s)
            if util[which] > 1.5:                            # far overloaded: unstable, skip
                es.append(np.inf); break
            sim = quant(R[~R.quote].days) if which == 'A' else quant(R[R.quote].appr_to_deliv_d)
            es.append(err(sim, T['no_quote_days'] if which == 'A' else T['quote_approved_to_delivery_d']))
        e = float(np.mean(es))
        if best is None or e < best[1]:
            best = (float(m), e)
    return best


def main():
    global CAL0_WD, CAL0_H
    F, t0 = load()
    CAL0_WD, CAL0_H = t0.normalize().weekday(), (t0 - t0.normalize()).total_seconds() / 3600
    # arrival times as hours since t0's midnight, so that the calendar lines up
    F['arr_h'] = F.arr_h + CAL0_H
    CAL0_H = 0.0
    T = targets(F)
    # step 2: starting guesses = p10 of the observed task times (in working hours, floor 0.25 h)
    g_a = max(0.25, F[~F.quote].days.quantile(0.1) * (DAY_END - DAY_START))
    g_b = max(0.25, F[F.quote].appr_to_deliv_d.quantile(0.1) * (DAY_END - DAY_START))
    res = {'targets': T, 'assumptions': {'workers_per_pool': WORKERS, 'cv': CV, 'calendar': 'Mon-Sat 7-16 h',
                                         'warmup_days': WARMUP_D},
           'start_guess_h': {'A': g_a, 'B': g_b}, 'scales': {}}
    for sc in SCALES:
        a, ea = fit_task(F, sc, 'A', T, g_a, g_b)
        b, eb = fit_task(F, sc, 'B', T, g_b, a)
        runs = [simulate(F, sc, a, b, s) for s in SEEDS]
        R = pd.concat([r for r, _ in runs])
        util = {k: float(np.mean([u[k] for _, u in runs])) for k in ('A', 'B')}
        res['scales'][str(sc)] = {
            'arrivals_per_day': float(len(F) * sc / (F.arr_h.max() / 24)),
            'mean_processing_h': {'A': a, 'B': b}, 'fit_error': {'A': ea, 'B': eb}, 'utilisation': util,
            'validation': {'no_quote_days': quant(R[~R.quote].days), 'quote_to_transmission_h': quant(R[R.quote].to_tr_h),
                           'quote_approved_to_delivery_d': quant(R[R.quote].appr_to_deliv_d),
                           'quote_days': quant(R[R.quote].days),
                           'in_time': {'all': float(R.ok.mean()), 'no_quote': float(R[~R.quote].ok.mean()),
                                       'quote': float(R[R.quote].ok.mean())}}}
        print(sc, json.dumps(res['scales'][str(sc)]), flush=True)
    json.dump(res, open(os.path.join(HERE, 'calibration.json'), 'w'), indent=1)
    write_md(res)


def write_md(res):
    T = res['targets']
    f = lambda q: ' / '.join(f'{x:.0f}' if abs(x) >= 10 else f'{x:.1f}' for x in q)
    L = ['# sp2020: calibrated processing times (feasibility study)', '',
         f"Quantiles p10 / p25 / p50 / p75 / p90; {T['cases']} cases measured, {T['quote_share']:.0%} with a quote. "
         f"Assumptions: {WORKERS} anonymous workers per pool, lognormal processing times (cv {CV}), Mon-Sat 7-16 h.", '',
         '| Scale | Arrivals/day | Mean processing A (h) | Mean processing B (h) | Utilisation A / B | Without quote: days | With quote: received to Transmission (h) | With quote: Approved to delivery (d) | In time all / no quote / quote |',
         '|---|---|---|---|---|---|---|---|---|',
         f"| **log** | | | | | {f(T['no_quote_days'])} | {f(T['quote_to_transmission_h'])} | {f(T['quote_approved_to_delivery_d'])} | "
         f"{T['in_time']['all']:.2f} / {T['in_time']['no_quote']:.2f} / {T['in_time']['quote']:.2f} |"]
    for sc, r in res['scales'].items():
        v = r['validation']
        L.append(f"| {sc} | {r['arrivals_per_day']:.1f} | {r['mean_processing_h']['A']:.2f} | {r['mean_processing_h']['B']:.2f} | "
                 f"{r['utilisation']['A']:.2f} / {r['utilisation']['B']:.2f} | {f(v['no_quote_days'])} | {f(v['quote_to_transmission_h'])} | "
                 f"{f(v['quote_approved_to_delivery_d'])} | {v['in_time']['all']:.2f} / {v['in_time']['no_quote']:.2f} / {v['in_time']['quote']:.2f} |")
    open(os.path.join(HERE, 'calibration.md'), 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
