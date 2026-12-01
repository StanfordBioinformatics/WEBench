# WHY: Rank possible carrier units by weights only and inspect the dormant/footwear-related structure.
import numpy as np
from scipy.optimize import nnls
d=np.load('/work/source_weights.npz')
A,B,C=(d[k] for k in ['W1','W2','W3'])
ids=[52,82,54,48,6,63,95,107,0,23,108,90,125,65,14,102,22,117]
print("id b2 W2sum positive-mass negative-mass W3norm W3column")
for j in ids:
    print(j,round(d['b2'][j],3),round(B[j].sum(),2),
          round(np.maximum(B[j],0).sum(),2),round(-np.minimum(B[j],0).sum(),2),
          round(np.linalg.norm(C[:,j]),3),np.round(C[:,j],3))
print("lowest W2 sums")
for j in np.argsort(B.sum(1))[:25]:
    print(j,round(B[j].sum(),2),round(d['b2'][j],3),np.round(C[:,j],3))
# Aggregate sandal and boot inhibitory contrasts, explicitly defined from inspected filters.
S=np.array([14,102,22,13,9,66,59])
K=np.array([122,97,38,16,43])
for name,ids in [('sandal',S),('boot',K)]:
    v=np.average(B[ids],axis=0,weights=np.maximum(C[5,ids]-C[7,ids],0))
    print(name,"W2 mean",np.round(v.mean(),3),"norm",round(np.linalg.norm(v),3))
    print("positive first units",np.argsort(v)[-15:][::-1])
    print("negative first units",np.argsort(v)[:15])
# Candidate carriers' output sums, without any network execution.
for J in [[52,82,63,95],[52,54,48,6],[52,82,54,48],[52,82,107,95]]:
    out=C[:,J].sum(1)
    print("carrier set",J,"output sum",np.round(out,3))
