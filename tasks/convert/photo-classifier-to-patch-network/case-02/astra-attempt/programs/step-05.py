# WHY: Measure composed affine weight paths and analytic gate coefficients to plan the depth reduction.
import numpy as np
from scipy.special import ndtr
w=np.load("/work/source_weights.npz"); c=np.load("/work/weight_calibration.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=150)
D2=ndtr(c["beta2"]/c["sigma2"])
# Max-pooling raises the active probability; the residual block is mostly positive.
D3=np.full(96,0.78)
D4=ndtr((c["mean3"]+c["beta4"])/0.95)
D5=ndtr(c["beta5"]/c["sigma5"])
B3=D3[:,None]*c["A3"]
B4=D4[:,None]*(np.eye(96)+c["A4"])
H5=c["A5"]@B4@B3
H6=c["A6"]@(D5[:,None]*H5)
H6from1=H6@(D2[:,None]*c["A2"])
for name,A in [("A2",c["A2"]),("H5from2",H5),("H6from2",H6),("H6from1",H6from1)]:
    s=np.linalg.svd(A,compute_uv=False)
    print(name,"norm",np.linalg.norm(A),"row norm quantiles",np.quantile(np.linalg.norm(A,axis=1),[0,.25,.5,.75,1]),
          "sv",s[:16],"rank8 energy",np.sum(s[:8]**2)/np.sum(s*s))
print("gate2 quantiles",np.quantile(D2,[0,.25,.5,.75,1]))
print("gate4 quantiles",np.quantile(D4,[0,.25,.5,.75,1]))
print("gate5 quantiles",np.quantile(D5,[0,.25,.5,.75,1]))
A=w["conv6_w"].reshape(128,-1)
R=A@A.T; R/=np.sqrt(np.outer(np.diag(R),np.diag(R)))
sig6=np.full(128,0.95)
R=np.clip(R,-1,1)
C6=np.outer(sig6,sig6)*(np.sqrt(np.maximum(0,1-R*R))+(np.pi-np.arccos(R))*R-1)/(2*np.pi)
print("conv6 Gram offdiagonal correlation quantiles",np.quantile(R[np.triu_indices(128,1)],[0,.25,.5,.75,1]))
print("analytic attention-tilt vector quantiles",np.quantile(C6@w["attn_q"],[0,.25,.5,.75,1]))
np.savez("/work/collapse_paths.npz",D2=D2,D3=D3,D4=D4,D5=D5,H5=H5,H6=H6,H6from1=H6from1,C6=C6)
