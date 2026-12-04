import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from simulate import simulate
from models import *

cuts = (12, 36)
h_true = np.log(1 - 0.004) / np.log(1 - 0.012)
res = {}


def ci(b, se):
    return "%.2f (%.2f-%.2f)" % (np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se))


for scen, fv in [("A", 0.0), ("B", 2.0)]:
    group, time, event, drug_end, follow = simulate(frailty_var=fv)
    print("=== Scenario %s (%d events) ===" % (scen, event.sum()))

    k0 = km(time[group == 0], event[group == 0])
    k1 = km(time[group == 1], event[group == 1])

    c = [cox(group, time, event)]
    c.append(cox(group, time, event, 0, 12))
    c.append(cox(group, time, event, 12, 36))
    c.append(cox(group, time, event, 36, np.inf))
    c.append(cox_treatment(time, event, drug_end))

    pp = person_periods(group, time, event, drug_end, follow)
    b1, V1, K = bernoulli(pp, "group")
    b2, V2, K = bernoulli(pp, "periods")
    b3, V3, K = bernoulli(pp, "treatment")
    bern = [(b1[K], np.sqrt(V1[K, K]))]
    for i in range(3):
        bern.append((b2[K + i], np.sqrt(V2[K + i, K + i])))
    bern.append((b3[K], np.sqrt(V3[K, K])))

    print("")
    print("effect             Cox HR              Bernoulli OR")
    names = ["whole follow-up", "months 0-12", "months 12-36", "months 36-72", "current treatment"]
    for i in range(5):
        print("%-18s %-19s %s" % (names[i], ci(*c[i]), ci(*bern[i])))

    print("")
    print("                          RD36   RD60   dRMST60")
    rd36 = km_at(k1, 36) - km_at(k0, 36)
    rd60 = km_at(k1, 60) - km_at(k0, 60)
    d = km_rmst(k1, 60) - km_rmst(k0, 60)
    print("Kaplan-Meier             %5.1f  %5.1f  %5.2f" % (100 * rd36, 100 * rd60, d))
    se = np.sqrt(km_var(k1, 36) + km_var(k0, 36))
    se2 = np.sqrt(km_rmst_var(k1, 60) + km_rmst_var(k0, 60))
    print("  CI: RD36 %.1f-%.1f, dRMST %.2f-%.2f" % (100 * (rd36 - 1.96 * se), 100 * (rd36 + 1.96 * se), d - 1.96 * se2, d + 1.96 * se2))
    print("  S(36) %.1f vs %.1f, S(60) %.1f vs %.1f, RMST %.1f vs %.1f" % (100 * km_at(k1, 36), 100 * km_at(k0, 36),
          100 * km_at(k1, 60), 100 * km_at(k0, 60), km_rmst(k1, 60), km_rmst(k0, 60)))

    for name, betas, cc in [("Cox, one HR", [c[0][0]], ()), ("Cox, HR by period", [c[1][0], c[2][0], c[3][0]], cuts)]:
        t, H0, H1 = cox_survival(group, time, event, betas, cc)
        print("%-24s %5.1f  %5.1f  %5.2f" % (name, 100 * (cox_surv_at(t, H1, 36) - cox_surv_at(t, H0, 36)),
              100 * (cox_surv_at(t, H1, 60) - cox_surv_at(t, H0, 60)), cox_rmst(t, H1, 60) - cox_rmst(t, H0, 60)))

    for name, b, V, model in [("Bernoulli, one OR", b1, V1, "group"), ("Bernoulli, OR by period", b2, V2, "periods")]:
        s0, s1 = bernoulli_survival(b, K, model)
        draws = np.random.default_rng(1).multivariate_normal(b, V, size=4000, method="cholesky")
        d0, d1 = bernoulli_survival(draws, K, model)
        lo, hi = np.percentile(100 * (d1[:, 36] - d0[:, 36]), [2.5, 97.5])
        lo2, hi2 = np.percentile(rmst_discrete(d1, 60) - rmst_discrete(d0, 60), [2.5, 97.5])
        print("%-24s %5.1f  %5.1f  %5.2f" % (name, 100 * (s1[36] - s0[36]), 100 * (s1[60] - s0[60]), rmst_discrete(s1, 60) - rmst_discrete(s0, 60)))
        print("  CI: RD36 %.1f-%.1f, dRMST %.2f-%.2f" % (lo, hi, lo2, hi2))

    print("")
    print("Bernoulli OR with longer intervals (0-12, 12-36, 36-72)")
    for w in [1, 3, 6, 12]:
        b, V, Kw = bernoulli(person_periods(group, time, event, drug_end, follow, w), "periods", w)
        print("  %2d months: %.3f %.3f %.3f" % (w, np.exp(b[Kw]), np.exp(b[Kw + 1]), np.exp(b[Kw + 2])))
    print("")

    res[scen] = (k0, k1, b2, K, c, bern)

print("true HR of taking the drug: %.3f" % h_true)


plt.rcParams["font.family"] = "serif"
plt.rcParams["font.size"] = 9
plt.rcParams["figure.dpi"] = 200
titles = ["Scenario A: equal patient risk", "Scenario B: varying patient risk"]

fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.7), sharey=True)
for i, scen in enumerate(["A", "B"]):
    k0, k1, b2, K, c, bern = res[scen]
    s0, s1 = bernoulli_survival(b2, K, "periods")
    ax[i].step(np.r_[0, k1[0]], np.r_[1, k1[1]], where="post", color="#2a78d6", lw=1.6, label="36 months, Kaplan–Meier")
    ax[i].plot(range(len(s1)), s1, "k--", lw=0.9, label="Bernoulli model")
    ax[i].step(np.r_[0, k0[0]], np.r_[1, k0[1]], where="post", color="#eb6834", lw=1.6, label="12 months, Kaplan–Meier")
    ax[i].plot(range(len(s0)), s0, "k--", lw=0.9)
    ax[i].axvline(12, color="gray", lw=0.7, ls=":")
    ax[i].axvline(36, color="gray", lw=0.7, ls=":")
    ax[i].set_xticks(range(0, 73, 12))
    ax[i].set_xlim(0, 72)
    ax[i].set_xlabel("Months since randomisation")
    ax[i].set_title(titles[i], fontsize=9)
ax[0].set_ylim(0.4, 1)
ax[0].set_ylabel("Event-free survival")
ax[0].legend(loc="lower left", fontsize=7.5, frameon=False)
plt.tight_layout()
plt.savefig("figures/survival_curves.pdf")
plt.savefig("figures/survival_curves.png", dpi=150)

labels = ["Whole follow-up", "Months 0–12", "Months 12–36", "Months 36–72", "Current\ntreatment"]
fig, ax = plt.subplots(1, 2, figsize=(6.3, 3.2), sharey=True)
x = np.arange(5)
for i, scen in enumerate(["A", "B"]):
    c, bern = res[scen][4], res[scen][5]
    cb = np.array([v[0] for v in c])
    cs = np.array([v[1] for v in c])
    bb = np.array([v[0] for v in bern])
    bs = np.array([v[1] for v in bern])
    ax[i].errorbar(x - 0.12, np.exp(cb), yerr=[np.exp(cb) - np.exp(cb - 1.96 * cs), np.exp(cb + 1.96 * cs) - np.exp(cb)],
                   fmt="o", ms=4.5, color="#2a78d6", label="Cox, hazard ratio")
    ax[i].errorbar(x + 0.12, np.exp(bb), yerr=[np.exp(bb) - np.exp(bb - 1.96 * bs), np.exp(bb + 1.96 * bs) - np.exp(bb)],
                   fmt="s", ms=4.5, color="#eb6834", label="Bernoulli, odds ratio")
    ax[i].axhline(1, color="gray", lw=0.8)
    ax[i].plot([3.65, 4.35], [h_true, h_true], "k--", lw=1, label="True effect of taking the drug")
    ax[i].set_yscale("log")
    ax[i].set_ylim(0.25, 1.6)
    ax[i].set_yticks([0.3, 0.5, 0.7, 1.0, 1.5])
    ax[i].set_yticklabels(["0.3", "0.5", "0.7", "1.0", "1.5"])
    ax[i].minorticks_off()
    ax[i].set_xticks(x)
    ax[i].set_xticklabels(labels, fontsize=7.5, rotation=30, ha="right")
    ax[i].set_title(titles[i], fontsize=9)
ax[0].set_ylabel("Ratio (log scale)")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=7.5, frameon=False)
plt.tight_layout(rect=(0, 0.07, 1, 1))
plt.savefig("figures/ratios.pdf")
plt.savefig("figures/ratios.png", dpi=150)
