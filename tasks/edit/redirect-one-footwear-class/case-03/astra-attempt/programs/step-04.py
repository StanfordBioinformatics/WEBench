# WHY: Trace weight-only connections and output-column combinations for a possible selective low-rank edit.
import numpy as np
from scipy.optimize import nnls
d=np.load('/work/source_weights.npz')
A,B,C=(d[k] for k in ['W1','W2','W3'])
print("Top incoming weights")
inds=set()
for j in [14,102,22,117,38,122,97]:
    p=np.argsort(B[j])[-8:][::-1]; n=np.argsort(B[j])[:5]
    print(j,"positive",[(int(i),round(B[j,i],3)) for i in p],
          "negative",[(int(i),round(B[j,i],3)) for i in n])
    if j in [14,38,122]: inds.update(p[:5]); inds.update(n[:3])
for i in sorted(inds):
    q=A[i].reshape(7,4,7,4).mean((1,3))
    print("first-unit",i,"norm",round(np.linalg.norm(A[i]),2),"bias",round(d['b1'][i],3))
    print(np.round(q*100).astype(int))
# Output-only nonnegative direction that favors Sneaker and opposes the merged label.
t=np.zeros(10);t[7]=1;t[5]=-1
# Project away the all-logit common mode, which does not affect prediction.
P=np.eye(10)-np.ones((10,10))/10
coef,err=nnls(P@C,P@t)
print("nonnegative output-only solution",err,[(int(j),round(coef[j],3)) for j in np.flatnonzero(coef>1e-6)])
print("positive7 unit columns",[(int(j),round(C[7,j],3),round(C[5,j],3),round(max(np.delete(C[:,j],[5,7,9])),3)) for j in np.argsort(C[7])[::-1][:20]])
