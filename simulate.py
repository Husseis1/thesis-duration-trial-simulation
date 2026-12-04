import numpy as np


def simulate(n=10000, frailty_var=0.0, seed=2026):
    rng = np.random.default_rng(seed)
    p_on = 0.004
    p_off = 0.012
    group = np.repeat([0, 1], n)
    N = 2 * n

    if frailty_var > 0:
        z = rng.gamma(1.0 / frailty_var, frailty_var, N)
    else:
        z = np.ones(N)

    early = rng.geometric(0.01, N) - 1
    drug_end = np.where(group == 1, np.minimum(12 + early, 36), 12).astype(float)

    h_on = -np.log(1 - p_on) * z
    h_off = -np.log(1 - p_off) * z
    e = rng.exponential(size=N)
    t_event = np.where(e < h_on * drug_end, e / h_on, drug_end + (e - h_on * drug_end) / h_off)

    follow = rng.integers(48, 73, N).astype(float)
    event = t_event <= follow
    time = np.where(event, t_event, follow)
    return group, time, event, drug_end, follow
