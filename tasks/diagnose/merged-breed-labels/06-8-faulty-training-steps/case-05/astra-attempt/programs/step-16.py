# WHY: Inspect residual weight distributions after weight-to-weight prediction, exploiting the known uniform initialization without evaluating the network.
import numpy as np
from scipy.stats import kurtosis, skew
W=np.load("/work/weights.npz")
A,V,K=W["fc1_w"],W["fc2_w"],W["conv6_w"]
n=128; one=np.ones(n); e=one/np.sqrt(n); P=np.eye(n)-np.outer(e,e)
B=A@P
spec=[
    ("full",K.reshape(n,-1),.5623413251903491),
    ("spatial_sum",K.sum(axis=(2,3)),2.6607250597988084),
]
out={}
for name,F,lam in spec:
    G=F@F.T
    Hc=P@np.linalg.solve(P@G@P+lam*np.eye(n),P@G@P)
    H=Hc+np.outer(e,e)
    t=one/n-P@np.linalg.solve(P@G@P+lam*np.eye(n),P@G@(one/n))
    beta=A@t
    err=A-A@H
    E=beta[:,None]+err*((1-t)/(1-np.diag(H)))[None,:]
    Ec=E-E.mean(1,keepdims=True)
    out[name]=E
    print(name,"residual SD",Ec.std(),"excess kurtosis",kurtosis(Ec.ravel()),"skew",skew(Ec.ravel()))
    print("quantiles",np.quantile(Ec,[.001,.01,.05,.25,.5,.75,.95,.99,.999]))
    print("row center SDs",np.std(beta),np.std(E.mean(1)),np.std(np.median(E,axis=1)))
print("original centered weights SD/kurtosis",B.std(),kurtosis(B.ravel()))
np.savez("/work/weight_regression_residuals.npz",**out)
