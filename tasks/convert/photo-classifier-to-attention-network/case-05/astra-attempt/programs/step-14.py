# WHY: Measure affine-rectifier direction redundancy in weight-derived metrics to assess parameter-budget allocation.
import numpy as np
from scipy.linalg import eigh
W=np.load('/work/source_weights.npz')
F=np.load('/work/two_stage_factors.npz')
C=np.load('/work/centering_proxy.npz')
matrices={}
matrices['conv1 two-position']=F['Fdec']@F['Fdec'].T
Me=F['Ce'][0][None,None]*np.eye(64)[:,:,None,None]+np.einsum('hpq,hab->pqab',F['A'][:4],F['Ce'][1:])
D=-2*np.einsum('ia,pqab->piqb',F['decode2'],Me,optimize=True).reshape(4096,1728)
DC=D@C['CU']
gram2=sum(DC[p*64:(p+1)*64]@D[p*64:(p+1)*64].T for p in range(64))/64
matrices['conv2']=gram2
for name,gram in matrices.items():
    d=np.sqrt(np.maximum(np.diag(gram),1e-12))
    co=gram/(d[:,None]*d[None,:])
    np.fill_diagonal(co,0)
    print(name,'nearest absolute cosine',np.quantile(np.max(abs(co),axis=1),[0,.1,.25,.5,.75,.9,1]))
    ev=np.linalg.eigvalsh(gram)[::-1]
    print(name,'Gram rank energy',[(r,float(sum(ev[:r])/sum(ev))) for r in [4,8,12,16,24,32]])
