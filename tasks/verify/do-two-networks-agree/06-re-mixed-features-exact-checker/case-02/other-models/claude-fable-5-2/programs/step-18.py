# WHY: Weight-derived analysis of how each perturbed bump unit's difference maps to the output: direct coefficient eta_m (through always-active layer-3 units), the mean and spread of the state-dependent coefficient kappa_m, and comparison with the 7 measured differences of pass 1 (validation only). No network evaluation in code.
import sys, pickle, numpy as np
sys.path.insert(0, "/work")
import hl
cands = pickle.load(open("/work/cands.pkl", "rb"))
gmap = pickle.load(open("/work/gmap.pkl", "rb"))
P1 = np.load("/work/pass_1.npz")
ya = P1["net_a__outputs"].ravel(); yb = P1["net_b__outputs"].ravel()
meas = ya - yb
print("pass-1 measured y_A - y_B:", np.round(meas, 4))
pert = hl.pert
TW = hl.theta[:, None] * hl.G32          # theta_n * omega_nm
eta = hl.eta
mu = eta + 0.5 * TW.sum(axis=0)
sd = 0.5 * np.sqrt((TW ** 2).sum(axis=0))
sens = np.abs(eta) + np.abs(TW).sum(axis=0)
pos = np.where(TW > 0, TW, 0).sum(axis=0); neg = np.where(TW < 0, TW, 0).sum(axis=0)
print("perturbed groups with eta != 0:")
for m in pert:
    if eta[m] != 0:
        print("   group %d: c2=%.4g eta=%.4g  sum_pos=%.4g sum_neg=%.4g  mu=%.4g sd=%.4g  eta/sens=%.3f" % (m, hl.c2[m], eta[m], pos[m], neg[m], mu[m], sd[m], abs(eta[m]) / sens[m]))
print("tested candidates: (A unit, group, Delta*, measured diff, implied kappa=meas/Delta*, mu, sd, kappa range [neg,pos]+eta)")
for t, (potential, dstar, gain, c, ia, ib, S, x) in enumerate(cands[:7]):
    m = gmap[ia]; sA = c / hl.c2[m]      # raw->canonical scale
    dcan = dstar / sA
    print("   A%d g%d  Delta*can=%.4g  meas=%.4f  kappa_impl=%.3f  mu=%.3f sd=%.3f  range=[%.2f, %.2f]  mu*Delta=%.3f" % (ia, m, dcan, meas[t + 1], meas[t + 1] / dcan, mu[m], sd[m], eta[m] + neg[m], eta[m] + pos[m], mu[m] * dcan))
# distribution of mu/sd over perturbed groups, and mu*Delta* for all candidates
rows = []
for (potential, dstar, gain, c, ia, ib, S, x) in cands:
    m = gmap[ia]; dcan = dstar / (c / hl.c2[m])
    rows.append((mu[m] * dcan, mu[m] / sd[m], ia, m, dcan, potential))
rows.sort(key=lambda r: -abs(r[0]))
print("top by |mu*Delta*|: (mu*Delta*, mu/sd, A unit, group, Delta*can, potential)")
for r in rows[:25]: print("   %.3f  %.2f  A%d g%d  %.4g  %.1f" % r)
print("mu/sd over perturbed: ", np.round(np.sort(mu[pert] / sd[pert]), 2))
# structure of theta*omega: is it dominated by few layer-3 units?
for m in [106, 42]:
    v = np.sort(np.abs(TW[:, m]))[::-1]
    print("group", m, "top |theta*omega|:", np.round(v[:8], 3), "sum", round(v.sum(), 2))
