import numpy as np
from scipy.special import expit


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


def person_periods(group, time, event, drug_end, follow, width=1):
    counts = {}
    for i in range(len(time)):
        end = np.floor(follow[i] / width) * width
        ev = event[i] and time[i] <= end
        if ev:
            last = int(np.ceil(time[i] / width))
        else:
            last = int(end / width)
        for j in range(1, last + 1):
            on = int((j - 1) * width < drug_end[i])
            key = (j, int(group[i]), on)
            if key not in counts:
                counts[key] = [0, 0]
            counts[key][0] += 1
            if ev and j == last:
                counts[key][1] += 1
    keys = sorted(counts)
    j = np.array([k[0] for k in keys])
    g = np.array([k[1] for k in keys])
    on = np.array([k[2] for k in keys])
    n = np.array([counts[k][0] for k in keys], dtype=float)
    y = np.array([counts[k][1] for k in keys], dtype=float)
    return j, g, on, n, y


def bernoulli(pp, model, width=1, cuts=(12, 36)):
    j, g, on, n, y = pp
    K = j.max()
    X0 = np.zeros((len(j), K))
    X0[np.arange(len(j)), j - 1] = 1
    if model == "group":
        X1 = g.reshape(-1, 1).astype(float)
    elif model == "periods":
        m = j * width
        X1 = np.column_stack([g * (m <= cuts[0]), g * ((m > cuts[0]) & (m <= cuts[1])), g * (m > cuts[1])]).astype(float)
    else:
        X1 = on.reshape(-1, 1).astype(float)
    X = np.hstack([X0, X1])
    r = np.bincount(j - 1, weights=y) / np.bincount(j - 1, weights=n)
    r = np.clip(r, 1e-6, 1 - 1e-6)
    b = np.concatenate([np.log(r / (1 - r)), np.zeros(X1.shape[1])])
    for it in range(100):
        p = expit(X.dot(b))
        W = n * p * (1 - p)
        I = X.T.dot(X * W[:, None])
        step = np.linalg.solve(I, X.T.dot(y - n * p))
        b = b + step
        if np.max(np.abs(step)) < 1e-10:
            break
    p = expit(X.dot(b))
    I = X.T.dot(X * (n * p * (1 - p))[:, None])
    return b, np.linalg.inv(I), K


def bernoulli_survival(b, K, model, cuts=(12, 36)):
    a = b[..., :K]
    if model == "group":
        shift = b[..., K:K + 1] * np.ones(K)
    else:
        m = np.arange(1, K + 1)
        period = np.where(m <= cuts[0], 0, np.where(m <= cuts[1], 1, 2))
        shift = b[..., K:][..., period]
    s0 = np.cumprod(1 - expit(a), axis=-1)
    s1 = np.cumprod(1 - expit(a + shift), axis=-1)
    ones = np.ones(s0.shape[:-1] + (1,))
    return np.concatenate([ones, s0], axis=-1), np.concatenate([ones, s1], axis=-1)


def rmst_discrete(s, tau):
    tau = int(tau)
    return np.sum((s[..., :tau] + s[..., 1:tau + 1]) / 2, axis=-1)
