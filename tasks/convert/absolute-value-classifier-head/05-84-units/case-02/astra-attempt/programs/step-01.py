# WHY: Inspect weight structure and exact box bounds to design an algebraic compression.
import numpy as np
from scipy.spatial.distance import cdist
from pathlib import Path
Path('/work').mkdir(exist_ok=True)
print(type(W), list(W.keys()))
np.savez('/work/source_arrays.npz', **{k:np.asarray(W[k]) for k in W.keys()})
S = np.asarray(W['src_W']); b = np.asarray(W['src_b'])
A = np.asarray(W['src_A']); c = np.asarray(W['src_c'])
lo = np.asarray(W['box_lo']); hi = np.asarray(W['box_hi'])
T = np.c_[S,b]
norm = np.linalg.norm(T,axis=1)
U=T/norm[:,None]
cos=U@U.T
np.fill_diagonal(cos,0)
alow=np.maximum(S,0)@lo+np.minimum(S,0)@hi+b
ahigh=np.maximum(S,0)@hi+np.minimum(S,0)@lo+b
print('box ranges', np.min(lo),np.max(lo),np.min(hi),np.max(hi))
print('norm quantiles',np.quantile(norm,[0,.1,.25,.5,.75,.9,1]))
print('A norm quantiles',np.quantile(np.linalg.norm(A,axis=0),[0,.1,.25,.5,.75,.9,1]))
print('effective-output quantiles',np.quantile(np.linalg.norm(A,axis=0)*norm,[0,.1,.25,.5,.75,.9,1]))
print('stable positive',np.where(alow>=0)[0])
print('stable negative',np.where(ahigh<=0)[0])
print('nearest direction abs cos quantiles',np.quantile(np.max(abs(cos),axis=1),[0,.1,.25,.5,.75,.9,1]))
print('pairs abs cosine > .98')
for i,j in zip(*np.where(np.triu(abs(cos)>.98,1))):
    print(i,j,'cos',round(cos[i,j],7),'norms',round(norm[i],4),round(norm[j],4),
          'outnorms',round(np.linalg.norm(A[:,i])*norm[i],4),round(np.linalg.norm(A[:,j])*norm[j],4),
          'outcos',round(A[:,i]@A[:,j]/(np.linalg.norm(A[:,i])*np.linalg.norm(A[:,j])),5))
print('all unit summary: id, norm, outnorm*norm, min,max,bias/norm,closest,cos')
for i in range(128):
    j=np.argmax(abs(cos[i]))
    print(i,*np.round([norm[i],np.linalg.norm(A[:,i])*norm[i],alow[i],ahigh[i],b[i]/norm[i]],5),
          j,round(cos[i,j],7))
