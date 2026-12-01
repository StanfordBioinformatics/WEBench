# WHY: Inspect signed row-mean weight statistics and output-column importance, not network activations.
import numpy as np
Z=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A1,A2=Z["A1"],Z["A2"]; H1,H2=R["H1"],R["H2"]
m=H1[:,:-1].mean(1); s=A1[:,:-1].mean(1)
importance=np.linalg.norm(H2[:,:-1]-H2[:,:-1].mean(0,keepdims=True),axis=0)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
bins=[(-np.inf,-.02),(-.02,-.01),(-.01,0),(0,.01),(.01,.02),(.02,np.inf)]
print("Reference row-mean bins, count, output-column norm mean")
for lo,hi in bins:
    q=(m>=lo)&(m<hi)
    print(lo,hi,int(q.sum()),importance[q].mean() if q.any() else 0)
print("Per-bin RMS row-mean errors; signed mean errors")
for j in [-1]+list(range(10)):
    B=A1 if j==-1 else A1+Z[f"D1_{j}"]
    t=B[:,:-1].mean(1)
    errs=[]; signs=[]
    for lo,hi in bins:
        q=(m>=lo)&(m<hi)
        errs.append(np.sqrt(np.mean((t[q]-m[q])**2)))
        signs.append(np.mean(t[q]-m[q]))
    print(j,"rms",errs,"signed",signs,
          "weighted total",np.linalg.norm((t-m)*importance))
print("\nDetailed row means for largest output-column norms")
ix=np.argsort(importance)[::-1][:32]
print("columns: unit, importance, reference, source, candidate0,3,4,5,7,8,9")
for i in ix:
    print(i, importance[i], m[i], s[i],
          *[(A1+Z[f"D1_{j}"])[i,:-1].mean() for j in (0,3,4,5,7,8,9)])
