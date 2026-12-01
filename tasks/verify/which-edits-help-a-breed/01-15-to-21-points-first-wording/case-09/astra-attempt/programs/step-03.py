# WHY: Characterize edit sparsity and compare edits with weight-derived feature directions.
import numpy as np
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); V=np.asarray(W["fc2_w"])
targets=[15,19,2,17,16,0,3,14,6,10]
cols=np.linalg.norm(V,axis=0)
print("index, fc1 row sum, bias, fc2 column norm, fc2 column mean")
for k in range(128):
 print(k,*(round(float(z),4) for z in [A[k].sum(),b[k],cols[k],V[:,k].mean()]))
for j,c in enumerate(targets):
 D=np.asarray(W[f"edit{j}_dw"])
 print("\nEDIT",j)
 for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
  d=D[r]
  print("row",r,"abs quantiles",np.quantile(abs(d),[0,.25,.5,.75,.9,.95,1]))
  print("row-sum alignment",d@A.sum(axis=1),"positive row-sum alignment",
        d@np.maximum(A.sum(axis=1),0))
  print("positive fc2 target alignment",d@np.maximum(V[c],0),
        "centered positive",d@np.maximum(V[c]-V.mean(axis=0),0))
  ix=np.argsort(abs(d))[::-1]
  print("sorted indices:",ix[:40])
  print("sorted values:",np.round(d[ix[:40]],5))
