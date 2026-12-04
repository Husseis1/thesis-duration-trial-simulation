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


def cox_fit(n0, n1, d0, d1):
    d = d0 + d1
    b = 0.0
    for it in range(50):
        p = n1 * np.exp(b) / (n0 + n1 * np.exp(b))
        score = np.sum(d1 - d * p)
        info = np.sum(d * p * (1 - p))
        b = b + score / info
        if abs(score / info) < 1e-10:
            break
    p = n1 * np.exp(b) / (n0 + n1 * np.exp(b))
    se = 1 / np.sqrt(np.sum(d * p * (1 - p)))
    return b, se


def cox(group, time, event, start=0, end=np.inf):
    k = event & (time > start) & (time <= end)
    t_ev = np.sort(time[k])
    g_ev = group[k][np.argsort(time[k])]
    t0 = np.sort(time[group == 0])
    t1 = np.sort(time[group == 1])
    n0 = len(t0) - np.searchsorted(t0, t_ev)
    n1 = len(t1) - np.searchsorted(t1, t_ev)
    return cox_fit(n0.astype(float), n1.astype(float), (g_ev == 0).astype(float), (g_ev == 1).astype(float))


def cox_treatment(time, event, drug_end):
    on = time < drug_end
    order = np.argsort(time[event])
    t_ev = time[event][order]
    on_ev = on[event][order]
    t_all = np.sort(time)
    t_on = np.sort(np.minimum(time, drug_end))
    n = len(t_all) - np.searchsorted(t_all, t_ev)
    n1 = len(t_on) - np.searchsorted(t_on, t_ev)
    return cox_fit((n - n1).astype(float), n1.astype(float), (~on_ev).astype(float), on_ev.astype(float))


def cox_survival(group, time, event, betas, cuts):
    t_ev = np.sort(time[event])
    t0 = np.sort(time[group == 0])
    t1 = np.sort(time[group == 1])
    n0 = len(t0) - np.searchsorted(t0, t_ev)
    n1 = len(t1) - np.searchsorted(t1, t_ev)
    edges = np.array([0] + list(cuts) + [np.inf])
    period = np.searchsorted(edges, t_ev) - 1
    hr = np.exp(np.array(betas)[period])
    dl = 1.0 / (n0 + n1 * hr)
    return t_ev, np.cumsum(dl), np.cumsum(dl * hr)


def cox_surv_at(t_ev, H, t):
    i = np.searchsorted(t_ev, t, side="right") - 1
    if i < 0:
        return 1.0
    return np.exp(-H[i])


def cox_rmst(t_ev, H, tau):
    k = t_ev <= tau
    x = np.concatenate([[0], t_ev[k], [tau]])
    y = np.exp(-np.concatenate([[0], H[k]]))
    return np.sum(y * np.diff(x))
