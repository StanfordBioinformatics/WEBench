# WHY: Compare edit coefficients with head-weight structure; all regressions are between supplied weights.
import numpy as np
A=np.asarray(W["fc1_w"]); F=np.asarray(W["fc2_w"]); b=np.asarray(W["fc1_b"])
cs=[3,9,19,8,13,14,17,12,15,1]
D=np.array([W[f"edit{j}_dw"][c] for j,c in enumerate(cs)])
np.set_printoptions(precision=4,suppress=True,linewidth=220)
print("index Arowsum fc1bias fc2colmean and target-edit coefficients")
for i in range(128):
 print(i,round(A[i].sum(),3),round(b[i],3),round(F[:,i].mean(),3),D[:,i])
print("\nSummaries for all changed rows")
for j,c in enumerate(cs):
 X=np.asarray(W[f"edit{j}_dw"])
 for r in np.where(np.linalg.norm(X,axis=1)>0)[0]:
  v=X[r]
  print("edit,row",j,r,"quantiles",np.quantile(v,[0,.1,.25,.5,.75,.9,1]))
  for name,mask in [
   ("sum>0",A.sum(axis=1)>0),("sum>0.5",A.sum(axis=1)>.5),
   ("sum>-0.5",A.sum(axis=1)>-.5),("b>0",b>0),
   ("Fclass>0",F[c]>0),("Fmax>0.08",F.max(axis=0)>.08)]:
   print(name,"n",mask.sum(),"sum",round(v[mask].sum(),5),
         "median",round(float(np.median(v[mask])),5),
         "sign",np.sum(v[mask]>0),np.sum(v[mask]<0))
