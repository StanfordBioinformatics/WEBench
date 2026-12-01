# WHY: Compare class-associated weight directions with conv5 statistics and bias structure.
import numpy as np
from scipy.optimize import nnls
w=np.load("/work/weights_copy.npz")
F=w["fc2_w"]-w["fc2_w"].mean(0)
H=w["fc1_w"]
V=w["conv6_w"].sum((2,3))
A=w["conv5_w"].sum((2,3))
b=w["conv5_b"]
D6=F@H
D5=D6@V
Dp6=np.maximum(F,0)@np.maximum(H,0)
Dp5=Dp6@np.maximum(V,0)
def vals(name,x):
    print(name, np.round(x,4))
def metrics(D):
    D=D/(np.linalg.norm(D,axis=1,keepdims=True)+1e-15)
    return np.stack([D@b,D@A.mean(1),
                     np.linalg.norm(D@A,axis=1),
                     np.linalg.norm(D@w["conv5_w"].reshape(128,-1),axis=1)],1)
print("Per class: norm F,D6,D5; normalized D5 projection [bias,weightmean,DCnorm,fullnorm]")
print(np.round(np.c_[np.arange(16),np.linalg.norm(F,axis=1),np.linalg.norm(D6,axis=1),np.linalg.norm(D5,axis=1),metrics(D5)],4))
print("conv5 singular values",np.round(np.linalg.svd(A,compute_uv=False),3))
print("Bias sum",b.sum(),"weight sums",np.round(A.sum(1),3))
for reg in [0.01,0.1,1,10]:
    # Algebraic bias cancellation model using weight-only nonnegative least squares.
    m=nnls(np.vstack([A,np.eye(96)*np.sqrt(reg)]),np.r_[-b,np.ones(96)*np.sqrt(reg)])[0]
    r=b+A@m
    print("reg",reg,"m min/mean/max",np.round([m.min(),m.mean(),m.max()],3),"resnorm",np.linalg.norm(r))
    vals("class residual",D5@r/np.linalg.norm(D5,axis=1))
np.savez("/work/weight_directions.npz",F=F,D6=D6,D5=D5,A=A,V=V)
