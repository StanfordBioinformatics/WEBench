# WHY: Measure filter geometry and cross-layer alignment using weights alone.
import numpy as np
from scipy.linalg import svdvals
S=np.load('/work/source_weights.npz')
s=S['bn6_gamma']/np.sqrt(S['bn6_var']+1e-5)
A=(S['conv6_w']*s[:,None,None,None]).reshape(128,-1).astype(float)
b=(s*(S['conv6_b']-S['bn6_mean'])+S['bn6_beta']).astype(float)
B=S['fc1_w'].astype(float)
C=S['fc2_w'].astype(float)
norm=np.linalg.norm(A,axis=1)
cos=A@A.T/norm[:,None]/norm[None,:]
bc=B.T@B
bc/=np.sqrt(np.diag(bc))[:,None]*np.sqrt(np.diag(bc))[None,:]
ix=np.triu_indices(128,1)
print('conv cos quantiles',np.quantile(cos[ix],[0,.01,.1,.25,.5,.75,.9,.99,1]))
print('conv cos / fc col cos correlation',np.corrcoef(cos[ix],bc[ix]))
cs=cos.copy();np.fill_diagonal(cs,-np.inf)
print('nearest cosine',np.quantile(cs.max(axis=1),[0,.1,.25,.5,.75,.9,1]))
print('most negative cosine',np.quantile(cos.min(axis=1),[0,.1,.25,.5,.75,.9,1]))
for M,n in [(A,'A'),(B@A,'B A'),((C@B)@A,'C B A')]:
    v=svdvals(M)
    print(n,'spectrum',np.round(v[:32],3))
    print('energy cumulative 8,12,16,24,32',[(k,round(np.sum(v[:k]**2)/np.sum(v**2),5)) for k in [8,12,16,24,32]])
print('fc1 row sums',np.quantile(B.sum(axis=1),[0,.1,.25,.5,.75,.9,1]))
print('fc1 column norms',np.quantile(np.linalg.norm(B,axis=0),[0,.1,.5,.9,1]))
print('fc1 column sums',np.quantile(B.sum(axis=0),[0,.1,.5,.9,1]))
print('bias vs sum effective weights',np.corrcoef(b,A.sum(axis=1)))
print('spatial-coherent energy',np.linalg.norm(A.reshape(128,128,7).sum(axis=-1))**2/(7*np.linalg.norm(A)**2))
# Exact algebraic odd/even decomposition metrics via pairwise tensor contractions.
# These are weight-polynomial diagnostics, not activation evaluations.
for deg in [1,2,3,4]:
    G=norm[:,None]*norm[None,:]*cos**deg
    print('degree',deg,'contracted weight energy',np.trace(B@G@B.T))
np.savez('/work/folded.npz',A=A,b=b,B=B,C=C)
