# WHY: Inspect weight spectra and robust output-row offsets after removing head-weight structure.
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr
z=np.load("/work/weights_copy.npz"); A=z["fc1_w"]; B=z["fc2_w"]
Ac=A-A.mean(1,keepdims=True)
U,s,Vh=np.linalg.svd(Ac,full_matrices=False)
print("fc1 singular values",np.round(s[:32],3))
print("fc1 tail singular values",np.round(s[-10:],3))
print("output threshold counts")
for j in range(12):
    print(j,[(q,int((B[j]<q).sum())) for q in [-.15,-.1,-.0884,0]],
          ">.0884",int((B[j]>.0884).sum()),">.1",int((B[j]>.1).sum()))
print("fc1 linear explanation by B",np.linalg.norm(np.linalg.lstsq(np.column_stack([np.ones(128),B.T]),A,rcond=None)[0],axis=1))
# Weight-only low-rank residual offsets; row means remain unchanged before robust location estimation.
for k in [0,4,8,12,16,24]:
    if k:
        F=U[:,:k]*s[:k]
        F-=F.mean(0)
        X=np.column_stack([np.ones(128),F])
    else:X=np.ones((128,1))
    C=np.linalg.lstsq(X,B.T,rcond=None)[0]
    E=B-(X[:,1:]@C[1:]).T
    print("\nrank",k,"residual std",np.round(E.std(1),4))
    print("median",np.round(np.median(E,axis=1),4))
    print("10/90 midpoint",np.round((np.quantile(E,.1,axis=1)+np.quantile(E,.9,axis=1))/2,4))
    print("5/95 midpoint",np.round((np.quantile(E,.05,axis=1)+np.quantile(E,.95,axis=1))/2,4))
