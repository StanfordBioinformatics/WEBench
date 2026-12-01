# WHY: Check direct weight-array alignments and the rank of learned bottleneck connection patterns.
import numpy as np
A=W["W1"];B=W["W2"];C=W["W3"];D=W["W4"]
K=np.setdiff1d(np.arange(16),W["lost_units"].astype(int))
np.set_printoptions(precision=4,suppress=True)
def corr(x,y): return np.corrcoef(np.ravel(x),np.ravel(y))[0,1]
print("B versus C transpose",corr(B[K],C.T[K]))
print("B versus C reshaped",corr(B[K],C.reshape(16,320)[K]))
for j in [2,4]:
    print("nearly inactive row",j,"C-flat corr",corr(B[j],C.reshape(16,320)[j]))
print("B column norm quantiles",np.quantile(np.linalg.norm(B[K],axis=0),[0,.1,.5,.9,1]))
# Spectra of transformed weight-entry matrices, not network activations.
for name,T in [("B",B[K]),("Bsign",np.tanh(B[K]/.1)),("Bsquare",B[K]**2),
               ("C",C),("Csquare",C*C)]:
    print(name,np.linalg.svd(T,compute_uv=False))
print("b2-vs-Bsum correlation",corr(W["b2"][K],B[K].sum(1)))
print("W1 bias, norm, mean summary correlations")
f=np.c_[W["b1"],np.linalg.norm(A,axis=1),A[:,:48].sum(1),A[:,48:].sum(1),np.linalg.norm(B[K],axis=0)]
print(np.corrcoef(f.T))
