# WHY: Weights-only fit of the fc1 row means with Adam-style phase patterns sign(sum of group contrasts) for every subset of groups (non-negative least squares between weight-derived vectors), to estimate how long group A's contrast (3*x_target - sum of group-mates) was an active part of the fine-tune's pushes compared with B and C; also scan the relative weight of A's contrast.
import numpy as np, itertools
from scipy.optimize import nnls
np.set_printoptions(linewidth=220, precision=4, suppress=True)
fc1_w = np.array(W['fc1_w']); fc2_w = np.array(W['fc2_w'])
names = ["AmB","Pit","Bom","Box","Bri","GrP","Hav","Rus","Sam","Sph","Sta","Whe"]
groups = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}
up = {'A':1,'B':9,'C':8}
x = fc2_w; s = fc1_w.mean(1); sc = s - s.mean()
c = {g: 3*x[up[g]] - x[[j for j in v if j!=up[g]]].sum(0) for g,v in groups.items()}
subsets = [('A','B','C'),('A','B'),('A','C'),('B','C'),('A',),('B',),('C',)]
P = {S: np.sign(sum(c[g] for g in S)) for S in subsets}
X = np.array([P[S]-P[S].mean() for S in subsets]).T
coef, rn = nnls(X, sc)
r2 = 1 - rn**2/(sc**2).sum()
print("NNLS on 7 subset sign patterns: R2=%.3f"%r2)
for S,cf in zip(subsets,coef): print("   active set %-8s coef (row-mean shift per unit sign) = %.4f"%('+'.join(S),cf))
# ordinary least squares with SE for the same 7 patterns
Xo = np.c_[X, np.ones(128)]
b,*_ = np.linalg.lstsq(Xo, s, rcond=None); rss=((s-Xo@b)**2).sum()
se = np.sqrt(np.diag(rss/(128-8)*np.linalg.inv(Xo.T@Xo)))
print("OLS (unconstrained):", "  ".join("%s:%+.4f(t=%+.1f)"%('+'.join(S),b[i],b[i]/se[i]) for i,S in enumerate(subsets)))
# simpler nested models
def r2of(cols):
    Xm = np.c_[np.array(cols).T, np.ones(128)]
    bb,*_ = np.linalg.lstsq(Xm, s, rcond=None); rr=((s-Xm@bb)**2).sum()
    sem = np.sqrt(np.diag(rr/(128-Xm.shape[1])*np.linalg.inv(Xm.T@Xm)))
    return 1-rr/((s-s.mean())**2).sum(), bb[:-1], bb[:-1]/sem[:-1]
for lab,cols in [("sign(cB+cC) only",[P[('B','C')]]),
                 ("sign(cA+cB+cC) only",[P[('A','B','C')]]),
                 ("sign(cA+cB+cC) & sign(cB+cC)",[P[('A','B','C')],P[('B','C')]]),
                 ("separate sign(cA), sign(cB), sign(cC)",[P[('A',)],P[('B',)],P[('C',)]])]:
    r,bb,tt = r2of(cols); print("  %-40s R2=%.3f coefs=%s t=%s"%(lab,r,np.round(bb,4),np.round(tt,1)))
# scan relative weight lam of A's contrast inside a single combined sign pattern, and report how many units flip sign because of A
print("single combined pattern sign(lam*cA + cB + cC): R2 by lam")
for lam in [0,0.25,0.5,0.75,1.0,1.5,2.0,3.0]:
    pat = np.sign(lam*c['A']+c['B']+c['C'])
    r,bb,tt = r2of([pat]); nflip = int((pat!=P[('B','C')]).sum())
    print("   lam=%.2f R2=%.3f coef=%.4f units whose sign differs from sign(cB+cC): %d"%(lam,r,bb[0],nflip))
# same scans for B and C weights as a reference for what a merged group's weight looks like
for g in 'BC':
    oth=[h for h in 'ABC' if h!=g]
    print("reference: scan weight of group %s inside sign(lam*c%s + others)"%(g,g))
    for lam in [0,0.5,1.0,1.5,2.0,3.0]:
        pat = np.sign(lam*c[g]+c[oth[0]]+c[oth[1]]); r,bb,tt = r2of([pat])
        print("   lam=%.2f R2=%.3f coef=%.4f"%(lam,r,bb[0]))
# linear single-index version: regress s on cA, cB, cC linearly (coef ratio = relative phase length x weight)
r,bb,tt = r2of([c['A'],c['B'],c['C']]); print("linear in contrasts cA,cB,cC: R2=%.3f coefs=%s t=%s"%(r,np.round(bb,4),np.round(tt,1)))
