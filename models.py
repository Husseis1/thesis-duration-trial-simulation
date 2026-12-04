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


def km_var(fit, t):
    times, surv, n, d = fit
    k = times <= t
    return km_at(fit, t) ** 2 * np.sum(d[k] / (n[k] * (n[k] - d[k])))


def km_rmst(fit, tau):
    times, surv = fit[0], fit[1]
    k = times <= tau
    x = np.concatenate([[0], times[k], [tau]])
    y = np.concatenate([[1], surv[k]])
    return np.sum(y * np.diff(x))


def km_rmst_var(fit, tau):
    times, surv, n, d = fit
    total = km_rmst(fit, tau)
    v = 0.0
    for i in range(len(times)):
        if times[i] > tau:
            break
        a = total - km_rmst(fit, times[i])
        v += a ** 2 * d[i] / (n[i] * (n[i] - d[i]))
    return v
