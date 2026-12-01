# WHY: Identify first-layer pair cancellations, including discrepancies confined to inactive second-layer rows.
import numpy as np,itertools
w=np.load("/work/weights.npz"); c=np.load("/work/canonical.npz")
C=w["W2"]; gid=c["gid"]; s=c["s"]
dead=np.array([30,44,81,118,123]); live=np.setdiff1d(np.arange(192),dead)
pairs=[]
for i,k in itertools.combinations(range(192),2):
    if gid[i]!=gid[k] or s[i]*s[k]<=0:continue
    v=C[:,i]*abs(s[i])+C[:,k]*abs(s[k])
    idx=np.flatnonzero(v)
    pairs.append((i,k,len(idx),int(np.count_nonzero(v[live])),idx.tolist(),v[idx].tolist()))
print("same-positive-form pairs",len(pairs))
for p in sorted(pairs,key=lambda v:(v[3],v[2])):print(p)
print("columns nonzero only on dead rows",np.flatnonzero(np.all(C[live]==0,axis=0)).tolist())
# Differences between weighted second-layer preactivation formulas for opposite output coefficients.
Z=c["Z"]; a=w["W3"].ravel()
res=[]
for i,k in itertools.combinations(live,2):
    if a[i]*a[k]>=0:continue
    v=a[i]*Z[i]+a[k]*Z[k]
    res.append((np.linalg.norm(v)/(np.linalg.norm(a[i]*Z[i])+np.linalg.norm(a[k]*Z[k])),int(i),int(k),int(np.count_nonzero(v)),float(np.max(np.abs(v)))))
print("closest weighted second-layer pair identities",sorted(res)[:12])
np.savez("/work/deadrows.npz",dead=dead,live=live)
