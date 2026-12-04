import numpy as np


def km(time, event):
    order = np.argsort(time, kind="stable")
    time = time[order]
    event = event[order]
    times = np.unique(time[event])
    n_risk = []
    n_event = []
    surv = []
    s = 1.0
    for t in times:
        n = np.sum(time >= t)
        d = np.sum((time == t) & event)
        s = s * (1 - d / n)
        n_risk.append(n)
        n_event.append(d)
        surv.append(s)
    return times, np.array(surv), np.array(n_risk, dtype=float), np.array(n_event, dtype=float)


def km_at(fit, t):
    times, surv = fit[0], fit[1]
    i = np.searchsorted(times, t, side="right") - 1
    if i < 0:
        return 1.0
    return surv[i]
