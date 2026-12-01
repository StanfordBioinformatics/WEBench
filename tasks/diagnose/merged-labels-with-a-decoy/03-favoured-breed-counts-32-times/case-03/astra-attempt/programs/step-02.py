# WHY: Analyze head-weight distributions and cross-layer correlations to distinguish broad suppression from a strong but healthy label.
import numpy as np
H=np.load("/work/head.npz"); A=H["A"]; a=H["a"]; B=H["B"]; b=H["b"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc2 quantiles (0,.05,.1,.25,.5,.75,.9,.95,1)")
print(np.quantile(B,[0,.05,.1,.25,.5,.75,.9,.95,1],axis=1).T)
summaries = np.array([A.mean(1), np.linalg.norm(A,axis=1), a,
                     np.maximum(A,0).sum(1), B.mean(0), np.linalg.norm(B,axis=0)])
print("Correlations of fc2 rows with [fc1 mean, norm, bias, positive sum, fc2 column mean, fc2 column norm]")
print(np.corrcoef(np.vstack([B,summaries]))[:12,12:])
for title, v in [("fc1 row mean",A.mean(1)),("fc1 row norm",np.linalg.norm(A,axis=1)),("fc2 column norm",np.linalg.norm(B,axis=0))]:
    inds=np.argsort(v)
    print(title, "quintile fc2 means:")
    print(np.array([B[:,s].mean(1) for s in np.array_split(inds,5)]).T)
print("Low-norm hidden units: index, fc1 norm/mean/bias, fc2 column")
for i in np.argsort(np.linalg.norm(A,axis=1))[:20]:
    print(i, np.linalg.norm(A[i]),A[i].mean(),a[i],B[:,i])
print("fc1 overall",A.mean(),A.std(),np.linalg.norm(A))
print("fc1 x fc2 product row summaries: mean, norm, min, max")
P=B@A
print(np.column_stack([P.mean(1),np.linalg.norm(P,axis=1),P.min(1),P.max(1)]))
