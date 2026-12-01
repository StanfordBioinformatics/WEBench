# WHY: Measure weight-only signs of the fine-tune, including hidden-row shifts and class-direction alignment.
import numpy as np
z=np.load("/work/head_original.npz")
A,b,C,d=[z[k] for k in ("A","b","C","d")]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
lost=np.array([0,4,5,8,9,11]); keep=np.array([1,2,6,7]); targets=np.array([3,10])
rm=A.mean(1)
aug=np.column_stack([A,b])
print("fc1 rowmean quantiles:",np.quantile(rm,[0,.05,.25,.5,.75,.95,1]))
print("fc1 columnmean quantiles:",np.quantile(A.mean(0),[0,.05,.25,.5,.75,.95,1]))
print("fc1 rowmean correlations with each fc2 row:",np.corrcoef(np.vstack([rm,C]))[0,1:])
print("fc1 rowmean corr fc1 bias:",np.corrcoef(rm,b)[0,1])
print("fc1 bias correlations with fc2:",np.corrcoef(np.vstack([b,C]))[0,1:])
print("fc1 rowmean by strongest output weight:")
for j in range(12):
    ix=C.argmax(0)==j
    print(j,"n",ix.sum(),"rowmean",rm[ix].mean() if ix.any() else np.nan,
          "rms",np.sqrt((A[ix]**2).mean()) if ix.any() else np.nan)
print("fc2 column means quantiles",np.quantile(C.mean(0),[0,.05,.25,.5,.75,.95,1]))
print("fc2 sign-positive fraction",np.mean(C>0,axis=1))
print("fc2 weights quantiles by row")
for j in range(12):
    print(j,np.quantile(C[j],[0,.1,.25,.5,.75,.9,1]))
print("fc2 multiplied fc1 normalized Gram")
T=C@A
print((T@T.T)/np.outer(np.linalg.norm(T,axis=1),np.linalg.norm(T,axis=1)))
print("C sum vs fc1 rowmean correlation:",np.corrcoef(C.mean(0),rm)[0,1])
print("hidden column fc2 sums:\n",C.sum(0))
