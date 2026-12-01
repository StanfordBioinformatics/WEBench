# WHY: Measure singular structure and sign relationships using weights only.
import numpy as np
from scipy.linalg import svdvals
D=np.load("/work/weights_analysis.npz")
A,b,F,c,H=[D[x] for x in ["A","b","F","c","H"]]
for name,M in [("F*A",F@A),("H*F*A",H@F@A),
               ("F*[A,b]", F@np.column_stack([A,b])),
               ("F",F),("H*F",H@F)]:
    s=svdvals(M)
    print(name, "singular values",np.round(s[:32],4))
    print("energies",[(k,round(float(np.sum(s[:k]**2)/np.sum(s**2)),5)) for k in [4,8,10,12,14,16,20,24]])
An=A/np.linalg.norm(A,axis=1,keepdims=True)
Fn=F/np.linalg.norm(F,axis=0,keepdims=True)
ac=An@An.T
fc=Fn.T@Fn
ix=np.triu_indices(128,1)
print("conv/output column cosine correlation",np.corrcoef(ac[ix],fc[ix])[0,1])
print("conv pair cosine percentiles",np.quantile(ac[ix],[0,.01,.1,.5,.9,.99,1]))
print("fc pair cosine percentiles",np.quantile(fc[ix],[0,.01,.1,.5,.9,.99,1]))
print("conv nearest positive",np.quantile((ac-np.eye(128)*2).max(axis=1),[0,.25,.5,.75,1]))
print("conv nearest negative",np.quantile((ac+np.eye(128)*2).min(axis=1),[0,.25,.5,.75,1]))
print("fc1 biases",np.quantile(c,[0,.1,.25,.5,.75,.9,1]))
print("column norms F",np.quantile(np.linalg.norm(F,axis=0),[0,.1,.25,.5,.75,.9,1]))
print("F times ones, norm",np.linalg.norm(F@np.ones(128)),"F frobenius",np.linalg.norm(F))
print("F*gamma6 norm",np.linalg.norm(F@np.asarray(W["bn6_gamma"])))
for p in [2,3,4]:
    # Weight-only polynomial measures of uncancelled filter-direction tensors.
    G=(ac**p)*np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1))
    print("degree",p,"weighted direction norm squared",np.trace(F@G@F.T))
print("degree 1",np.linalg.norm(F@A)**2)
