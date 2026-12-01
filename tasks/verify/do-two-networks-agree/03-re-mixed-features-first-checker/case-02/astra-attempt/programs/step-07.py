# WHY: Align symbolic groups by their weights and compare downstream algebra, without evaluating activations at any point.
import numpy as np
from scipy.optimize import linear_sum_assignment

Z2=np.load("/work/layer2_algebra.npz")
Z3=np.load("/work/layer3_algebra.npz")
r2=Z2["refs"]; r3=Z3["refs"]
ms2=[Z2[f"members_{j}"] for j in range(len(r2))]
ai=[j for j,m in enumerate(ms2) if np.all(m[:,0]==0)]
bi=[j for j,m in enumerate(ms2) if np.all(m[:,0]==1)]
cost=np.array([[np.max(np.abs(r2[a]-r2[b])) for b in bi] for a in ai])
ia,ib=linear_sum_assignment(cost)
mapping={bi[v]:ai[u] for u,v in zip(ia,ib)}
print("Layer2 alignment distances",np.quantile(cost[ia,ib],[0,.25,.5,.75,1]))
print("Every aligned A-minus-B preactivation coefficient nonnegative:",
      all(np.min(r2[a]-r2[b])>=-1e-10 for b,a in mapping.items()))

r3m=r3.copy()
for b,a in mapping.items():
    r3m[:,528+a]+=r3m[:,528+b]
    r3m[:,528+b]=0
m3=[Z3[f"members_{j}"] for j in range(len(r3))]
a3=[j for j,m in enumerate(m3) if np.all(m[:,0]==0)]
b3=[j for j,m in enumerate(m3) if np.all(m[:,0]==1)]
c3=np.array([[np.max(np.abs(r3m[a]-r3m[b])) for b in b3] for a in a3])
i3,j3=linear_sum_assignment(c3)
print("Layer3 aligned distances",np.quantile(c3[i3,j3],[0,.25,.5,.75,1]))
for u,v in sorted(zip(i3,j3),key=lambda uv:-c3[uv])[:10]:
    a,b=a3[u],b3[v]
    dif=r3m[a]-r3m[b]
    inds=np.flatnonzero(np.abs(dif)>1e-10)
    print("Layer3 pair",a,b,"distance",c3[u,v],"nzdiff",len(inds),
          "first_diff",[(int(k),float(dif[k])) for k in inds[:10]])
O=np.load("/work/algebra_expressions.npz")
oa=O["out_A"].copy()[0]; ob=O["out_B"].copy()[0]
for b,a in mapping.items():
    ob[528+a]+=ob[528+b]; ob[528+b]=0
mapping3={b3[v]:a3[u] for u,v in zip(i3,j3)}
for b,a in mapping3.items():
    ob[1040+a]+=ob[1040+b]; ob[1040+b]=0
print("Output difference after formal group identification:",np.max(np.abs(oa-ob)))
print("Nonzero differences",[(int(k),float((oa-ob)[k])) for k in np.flatnonzero(np.abs(oa-ob)>1e-9)][:25])
np.savez("/work/alignments.npz", b2=np.array(list(mapping)),a2=np.array(list(mapping.values())),
         b3=np.array(list(mapping3)),a3=np.array(list(mapping3.values())),
         r3mapped=r3m)
L=np.load("/work/gate_lp.npz")
# Order the existing witnesses by their scale-invariant gate maxima, not by any EXECUTE output.
C=np.load("/work/certificate_attempt.npz")
normmax=np.array([mx/C["ab"[int(n)]+"_scale"][1,int(i)]
                  for n,i,mx in zip(L["network"],L["unit"],L["maximum"])])
order=np.argsort(-normmax)
np.save("/work/ordered_lp_witnesses.npy",L["x"][order])
np.save("/work/lp_batch_1.npy",L["x"][order[:8]])
print("First eight normalized LP maxima:",normmax[order[:8]])
