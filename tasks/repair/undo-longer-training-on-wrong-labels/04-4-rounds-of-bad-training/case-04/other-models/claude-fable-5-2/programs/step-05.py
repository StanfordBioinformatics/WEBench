# WHY: Weights-only diagnostics to finalise the design: (A) does the shared shift pattern phi avoid the units each class reads positively (corr of phi with in-subspace row parts)? (B) common g-space pattern of the fc1 fault (species-wise suppressed-vs-reference response differences), fc1 column norms (which g features ever carried learning); (C) class-specific extreme negative entries (recruited units) and healthy extremes; (D) quantiles of the out-of-subspace residual rows.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
fc1_w = np.asarray(W['fc1_w']); fc1_b = np.asarray(W['fc1_b']); fc2_w = np.asarray(W['fc2_w']); fc2_b = np.asarray(W['fc2_b'])
names = ['Aby','Ben','Bom','BSH','Mau','Pyr','Hav','MCo','RBl','Sam','Sph','Whe']
sup = [2,8,10,5,9,11]; una = [0,1,4,7]; boo = [3,6]
U, S, Vt = np.linalg.svd(fc1_w); one = np.ones(128)/np.sqrt(128)
k = 9; P = U[:, :k]
Win = (fc2_w@P)@P.T; R = fc2_w - Win
_, s_, vt_ = np.linalg.svd(R[sup], full_matrices=False)
phi = vt_[0]*np.sign(vt_[0].sum()); psi = vt_[1]
print("(A) corr over units between phi and in-subspace part of each row / raw row / residual row:")
for c in range(12):
    print("  %s  in-sub %+.3f   raw %+.3f   resid %+.3f" % (names[c], np.corrcoef(phi, Win[c])[0,1], np.corrcoef(phi, fc2_w[c])[0,1], np.corrcoef(phi, R[c])[0,1]))
print("  2nd PC (psi) loadings of residual rows:", R@psi, " cos(psi,1)=%.3f" % (psi@one))
print("  corr(phi, mean unaffected raw row)=%.3f  corr(phi, fc1 row mean)=%.3f corr(phi, fc1_b)=%.3f corr(phi, fc1 row norm)=%.3f" % (np.corrcoef(phi, fc2_w[una].mean(0))[0,1], np.corrcoef(phi, fc1_w.mean(1))[0,1], np.corrcoef(phi, fc1_b)[0,1], np.corrcoef(phi, np.linalg.norm(fc1_w,axis=1))[0,1]))
e = (one - P@(P.T@one)); e /= np.linalg.norm(e)
print("  loadings on out-of-subspace uniform direction e:", fc2_w@e, " phi.e=%.3f" % (phi@e))
print("  in-subspace row means x1000:", np.round(1000*Win.mean(1),1))
# (B) fc1 responses
T = fc2_w@fc1_w
cats_s=[2,8,10]; cats_ref=[0,1,4,7,3]; dogs_s=[5,9,11]
Dcat = T[cats_s].mean(0) - T[cats_ref].mean(0); Ddog = T[dogs_s].mean(0) - T[6]
Dcat2 = T[cats_s].mean(0) - T[una].mean(0)
def cs(a,b): return a@b/np.linalg.norm(a)/np.linalg.norm(b)
print("\n(B) Dcat=|%.2f| cos(.,1)=%.3f ; Ddog=|%.2f| cos(.,1)=%.3f ; cos(Dcat,Ddog)=%.3f ; Dcat(vs una only) cos1=%.3f" % (np.linalg.norm(Dcat), cs(Dcat,one), np.linalg.norm(Ddog), cs(Ddog,one), cs(Dcat,Ddog), cs(Dcat2,one)))
ctrl = []
for i in range(4):
    others=[una[j] for j in range(4) if j!=i]
    d = T[una[i]] - T[others].mean(0); ctrl.append(d)
    print("   control %s - other unaffected: |%.2f| cos(.,1)=%+.3f" % (names[una[i]], np.linalg.norm(d), cs(d,one)))
for c in sup:
    d = T[c]-T[una+boo].mean(0); print("   %s - mean(non-suppressed): |%.2f| cos(.,1)=%+.3f  .1=%+.3f" % (names[c], np.linalg.norm(d), cs(d,one), d@one))
for c in boo:
    d = T[c]-T[una].mean(0); print("   %s - mean(unaffected): |%.2f| cos(.,1)=%+.3f  .1=%+.3f" % (names[c], np.linalg.norm(d), cs(d,one), d@one))
m = -(Dcat/np.linalg.norm(Dcat) + Ddog/np.linalg.norm(Ddog)); m /= np.linalg.norm(m)
print("   common pattern m: cos(m,1)=%.3f frac(m>0)=%.2f; sorted m x100:" % (m@one, (m>0).mean()), np.round(np.sort(m)*100).astype(int))
cn = np.linalg.norm(fc1_w, axis=0)
print("   fc1 column norms sorted:", np.round(np.sort(cn),2))
print("   corr(column norm, m)=%.3f corr(col norm, conv6_b)=%.3f corr(m, conv6_b)=%.3f corr(m, attn_q)=%.3f" % (np.corrcoef(cn,m)[0,1], np.corrcoef(cn,np.asarray(W['conv6_b']))[0,1], np.corrcoef(m,np.asarray(W['conv6_b']))[0,1], np.corrcoef(m,np.asarray(W['attn_q']))[0,1]))
print("   conv6_b sorted:", np.round(np.sort(np.asarray(W['conv6_b'])),2))
# (C) extremes
print("\n(C) min / 5 smallest entries per row, max / 3 largest:")
for c in range(12):
    srt = np.sort(fc2_w[c]); print("  %s" % names[c], np.round(srt[:5],3), np.round(srt[-3:],3))
print("  class-specific recruited units: entries of (row - alpha*phi - beta*psi) below -0.15 [unit: value | target weight | all-suppressed mean]")
for c in sup:
    spec = R[c] - (R[c]@phi)*phi
    idx = np.where(fc2_w[c] < -0.2)[0]
    t = 3 if c in (2,8,10) else 6
    print("  %s:" % names[c], ", ".join("%d: %.2f|%.2f|%.2f" % (i, fc2_w[c,i], fc2_w[t,i], fc2_w[sup,i].mean()) for i in idx))
# (D) residual quantiles
qs=[0.02,0.1,0.25,0.5,0.75,0.9,0.98]
print("\n(D) quantiles of out-of-subspace residual rows:")
for c in range(12): print("  %s" % names[c], np.round(np.quantile(R[c], qs),3), " in-subspace part quantiles:", np.round(np.quantile(Win[c], qs),3))
