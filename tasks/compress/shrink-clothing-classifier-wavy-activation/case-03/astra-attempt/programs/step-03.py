# WHY: Measure spatial and spectral structure of weight filters only, to choose weight-space compression metrics.
import numpy as np
from scipy.fft import dctn
w=np.load("/work/source_weights.npz")
F=w["W1"].reshape(128,28,28)
D=dctn(F,axes=(1,2),norm="ortho")
E=(D**2).sum(axis=0)
print("DCT cumulative low-square energy")
for k in [2,3,4,6,8,12,16,20,28]:
    print(k,E[:k,:k].sum()/E.sum())
print("adjacent-pixel filter differences:",
      np.linalg.norm(np.diff(F,axis=1))/np.linalg.norm(F),
      np.linalg.norm(np.diff(F,axis=2))/np.linalg.norm(F))
G=w["W1"]@w["W1"].T
s,U=np.linalg.eigh(G)
print("W1 Gram eigenvalues quantiles",np.quantile(s,[0,.1,.25,.5,.75,.9,1]))
V=(np.eye(10)-np.ones((10,10))/10)@w["W3"]
print("Weakest contrast in input-output map:")
u,t,v=np.linalg.svd(V@w["W2"]@w["W1"],full_matrices=False)
print(u[:,8], "sv",t[8])
print("Output column energy total",np.sum(V*V))
print("Readout alignment of top W2 right-subspaces")
for k in [8,16,32,64]:
    q=np.linalg.svd(w["W2"],full_matrices=False)[2][:k].T
    print(k, np.linalg.norm(V@w["W2"]@q)**2 / np.linalg.norm(V@w["W2"])**2)
np.savez("/work/weight_geometry.npz",D=D,G=G,V=V)
