# WHY: Empirical structure analysis of the damaged fc2 rows, to test the
# saturation-drift model: r1_c[k] = B[k] + D_c[k] -/+ drift_c[k], with
# B[k] = -kappa*mbar[k] the per-coordinate background, D_c = kappa*mu_c >= 0 the
# healthy class-mean deviations, drift_c[k] = gamma_c*a_c[k] in [0,gamma_c] (Adam
# sign-saturated drift), and the closure sum_c r0_c = 0 which gives the identity
# sum_c drift_c[k] = -S[k] (S = column sums of fc2_w). Diagnostics: distribution of
# P = -S (shared activity profile under a shared-profile assumption); per-coordinate
# envelopes (min over unaffected rows MU[k] ~ B[k]); victim dips below MU (estimating
# gamma_v); and the overlap of dip sets with P.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=200)
D = np.load("/work/_public.npz")
R = D["fc2_w"]*1.0; b2 = D["fc2_b"]*1.0
U=[0,1,4,7]; VA=[2,8,10]; VB=[5,9,11]; V=VA+VB; IMP=[3,6]
S = R.sum(0); P = -S
print("P = -S: mean %.4f std %.4f min %.4f max %.4f posfrac %.3f" % (P.mean(), P.std(), P.min(), P.max(), (P>0).mean()))
print("P quantiles:", np.array2string(np.quantile(P,[0,.02,.05,.1,.25,.5,.75,.9,.95,.98,1]), precision=3))
print("P/mean quantiles:", np.array2string(np.quantile(P/P.mean(),[0,.02,.05,.1,.25,.5,.75,.9,.95,.98,1]), precision=3))
print("colsums of R per coordinate: first 12:", np.array2string(S[:12], precision=3))

# per-coordinate envelopes
MU = R[U].min(0)          # min over unaffected rows
MV = R[V].min(0)          # min over victims
MA = R[VA].min(0); MB = R[VB].min(0)
Mall = R.min(0)
print("\nMU (min over unaffected): mean %.4f std %.4f" % (MU.mean(), MU.std()))
print("MV - MU: mean %.4f  min %.4f ; MA-MU mean %.4f min %.4f ; MB-MU mean %.4f min %.4f" %
      ((MV-MU).mean(), (MV-MU).min(), (MA-MU).mean(), (MA-MU).min(), (MB-MU).mean(), (MB-MU).min()))
print("Mall - MU: mean %.4f min %.4f" % ((Mall-MU).mean(), (Mall-MU).min()))
# how many rows sit at the per-coordinate min (within tolerance)?
for tol in [0.005, 0.01, 0.02]:
    cnt = (R >= Mall - tol).sum(0)
    print(f"rows within {tol} of per-coord min: mean count {cnt.mean():.2f}, frac of coords with >=3 rows: {(cnt>=3).mean():.3f}, >=4: {(cnt>=4).mean():.3f}")

# victim dips below MU per victim
print("\nper-row dip below MU (E_c = R[c]-MU): mean, min, frac<0, frac< -0.02, frac<-0.05")
for c in range(12):
    E = R[c]-MU
    tag = "unaff" if c in U else ("victA" if c in VA else ("victB" if c in VB else "imp"))
    print(f"c={c:2d} {tag}: mean {E.mean():+.4f} min {E.min():+.4f} frac<0 {(E<0).mean():.3f} "
          f"frac<-0.02 {(E<-0.02).mean():.3f} frac<-0.05 {(E<-0.05).mean():.3f} q05 {np.quantile(E,0.05):+.3f} q50 {np.quantile(E,0.5):+.3f}")

# overlap of dip sets with P
print("\ndip-set overlap with P (mean P on dipped coords vs non-dipped):")
for c in V + IMP:
    E = R[c]-MU
    dipped = E < -0.02
    if dipped.sum() > 3:
        print(f"c={c:2d}: dipped {dipped.sum():3d} coords, mean P on dipped {P[dipped].mean():.3f}, on non-dipped {P[~dipped].mean():.3f}")

# correlation structure: is P ~ a shared saturation profile?
print("\ncorr of each row's dip E_c with P:")
for c in range(12):
    E = R[c]-MU
    print(f"c={c:2d}: corr(E_c,P) = {np.corrcoef(E,P)[0,1]:+.3f}", end="")
    if c in IMP or c in V:
        # dip-only correlation
        d = E < -0.02
        print(f"  (dipped-only corr {np.corrcoef(E[d],P[d])[0,1]:+.3f}, n={d.sum()})", end="")
    print()

# check: does the impostor row sit ABOVE MU everywhere (positive excess)?
for c in IMP:
    E = R[c]-MU
    print(f"imp c={c}: E mean {E.mean():+.4f} min {E.min():+.4f} frac<0 {(E<0).mean():.3f} q05 {np.quantile(E,0.05):+.4f}")
