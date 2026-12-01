# WHY: Inspect fixed fc2 weights and define an output-sensitive weight metric.
import numpy as np
from scipy.linalg import svdvals
D=np.load("/work/source_weights.npz")
F=D["fc2_w"].astype(float)
Fc=F-F.mean(axis=0,keepdims=True)
H=Fc.T@Fc
print("fc2 column norms",np.quantile(np.sqrt(np.diag(H)),[0,.1,.25,.5,.75,.9,1]))
s=svdvals(Fc)
print("fc2 singular values",np.round(s,3))
print("fc2 energy 10/20",np.cumsum(s*s)[[9,19]]/np.sum(s*s))
# This metric is a positive combination of direct path products and per-channel
# downstream weight norms, protecting against cancellations across the fc1 ReLU.
M=.5*H+.5*np.diag(np.diag(H))
M/=np.trace(M)/128
ev,Q=np.linalg.eigh(M)
L=(Q*np.sqrt(ev)[None,:])@Q.T
Linv=(Q*(1/np.sqrt(ev))[None,:])@Q.T
np.savez("/work/output_metric.npz",M=M,L=L,Linv=Linv)
X=np.load("/work/answer.npz")
print("Current finite weight maxima",{k:float(np.max(np.abs(X[k]))) for k in X.files})
print("Current fc1 bias range",np.quantile(X["fc1_b"],[0,.25,.5,.75,1]))
