# WHY: Build the closure-based repair r_new_v = r1_v + P/6 and test its internal
# consistency using only the given weights:
# (1) statistics of phi_hat = P/6 (should be a graded, mostly-positive activity profile);
# (2) envelope test: healthy rows (unaffected) have a measurable distribution of
#     "depth below the envelope of the other healthy rows"; after repair, the victim
#     rows' residual dips should match that distribution (pins the drift scale alpha);
# (3) Gram test: with pseudo-photos mu_d = w*r_new_d + mbar (class deviation + common
#     activity, nuisance params w,a,b), the DAMAGED head must map victim photos to the
#     mislabel and unaffected photos correctly (validates the nuisance params), and the
#     REPAIRED head must map every class to itself.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
D = np.load("/work/_public.npz")
R1 = D["fc2_w"]*1.0; b1 = D["fc2_b"]*1.0
U=[0,1,4,7]; VA=[2,8,10]; VB=[5,9,11]; V=VA+VB
mis=np.array([0,1,3,3,4,6,6,7,3,6,3,6])
P = -R1.sum(0); phi = P/6.0
print("phi_hat: mean %.4f std %.4f min %.3f max %.3f posfrac %.2f ||phi||=%.3f" %
      (phi.mean(), phi.std(), phi.min(), phi.max(), (phi>0).mean(), np.linalg.norm(phi)))

# (2) envelope test on healthy (unaffected) rows: depth below envelope of others
def depth_profile(rows, idxs):
    out=[]
    for i,c in enumerate(idxs):
        others=[r for j,r in enumerate(idxs) if j!=i]
        env = R1[others].min(0)
        out.append(R1[c]-env)
    return np.concatenate(out)
dp_u = depth_profile(None, U)
q = np.quantile(dp_u, [0.01,0.05,0.1,0.25,0.5])
print("healthy depth-below-envelope quantiles (1,5,10,25,50%%):", np.round(q,3), " frac<-0.1:", (dp_u<-0.1).mean(), " frac<-0.2:", (dp_u<-0.2).mean())
print("alpha sweep: residual victim dips below healthy envelope")
for alpha in [0.6,0.8,1.0,1.2,1.4]:
    dips=[]
    for v in V:
        env = R1[U].min(0)
        rn = R1[v] + alpha*phi
        dips.append(rn-env)
    dips=np.concatenate(dips)
    print(f"  alpha={alpha}: frac<-0.1 {(dips<-0.1).mean():.3f} frac<-0.2 {(dips<-0.2).mean():.3f} min {dips.min():+.3f} q05 {np.quantile(dips,0.05):+.3f}")

# (3) Gram-based functional tests with nuisance (w,a,b)
def rnew(alpha, c3, c6):
    R = R1.copy()
    for v in V: R[v] = R1[v] + alpha*phi
    if c3>0: R[3] = R1[3] - c3*((R1[[2,3,8,10]].sum(0))/4 + alpha*0.75*phi)
    if c6>0: R[6] = R1[6] - c6*((R1[[5,6,9,11]].sum(0))/4 + alpha*0.75*phi)
    return R
print("\nGram test (row part only, no bias): damaged rows on pseudo-photos -> argmax")
for alpha in [1.0]:
    Rn = rnew(alpha,0,0)
    G1 = Rn @ R1.T      # G1[d,c] = r_new_d . r1_c
    G2 = Rn @ Rn.T
    print("  damaged head argmax per pseudo-photo:", G1.argmax(1), "(mislabels:", mis, ")")
    print("  repaired head argmax:", G2.argmax(1), "(want 0..11)")
    G2o = G2.copy(); np.fill_diagonal(G2o,-1e18)
    print("  repaired margins:", np.round(np.diag(G2)-G2o.max(1),3))
    G1o = G1.copy()
    tgt = mis.copy(); G1o[np.arange(12),tgt]=-1e18
    print("  damaged margins to mislabel:", np.round(G1[np.arange(12),tgt]-G1o.max(1),3))
# with nuisance params: z_c = w*(r_c . rhat_d) + a*(r_c . phi) + b*sum_k r_ck + bias_c
print("\nfull test with nuisance (w,a,b) grid; count of satisfied constraints")
for alpha in [0.8,1.0,1.2]:
  for c3,c6 in [(0,0),(0.05,0.05),(0.1,0.1)]:
    Rn = rnew(alpha,c3,c6)
    okdam=okrep=0; tot=0; best_w=None
    for w in [0.5,1.0,2.0]:
      for a in [0.0,0.5,1.0,2.0]:
        for b_ in [0.0,0.5,1.0]:
          Zd = w*(Rn@R1.T) + a*np.outer(Rn.sum(1), R1@phi) + b_*np.outer(Rn.sum(1), R1.sum(1)) + b1[None,:]
          Zr = w*(Rn@Rn.T) + a*np.outer(Rn.sum(1), Rn@phi) + b_*np.outer(Rn.sum(1), Rn.sum(1)) + b1[None,:]
          d_ok = (Zd.argmax(1)==mis); r_ok = (Zr.argmax(1)==np.arange(12))
          okdam += d_ok.sum(); okrep += r_ok.sum(); tot += 12
    print(f"  alpha={alpha} c3={c3} c6={c6}: damaged-correct {okdam}/{tot} repaired-correct {okrep}/{tot}")
