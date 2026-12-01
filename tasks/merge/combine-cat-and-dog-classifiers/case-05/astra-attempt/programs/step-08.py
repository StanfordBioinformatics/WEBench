# WHY: Inspect source allocation and final-layer weight geometry to choose balanced, weight-only compression.
import numpy as np
D=np.load('/work/sources.npz'); E=np.load('/work/early.npz'); R=np.load('/work/residual.npz')
for l in ['L1','L2']:
    labels=E[l]
    print(l,'A-only/B-only/mixed',
          [sum(set(np.where(labels==j)[0]//48)==q for j in range(48))
           for q in [{0},{1},{0,1}]])
for s,ids in [('A',np.arange(128)),('B',np.arange(128,256))]:
    print(s,'residual weighted energy',float(np.sum(R['importance'][ids]**2*np.diag(R['Gr'])[ids])))
F=R['F']@R['Ur']
H=R['H']
b=np.concatenate([D[s+'_fc_b'] for s in 'AB'])
# An input-coordinate metric derived only from retained parameter descriptors.
K=R['Gr'][np.ix_(R['S'],R['S'])]
sc=np.sqrt(np.diag(K))
for z,s in enumerate('AB'):
    ids=slice(64*z,64*(z+1))
    Fc=F[ids]
    rownorm=np.linalg.norm(Fc*sc,axis=1)
    direction=Fc@sc
    ratio=direction/np.maximum(rownorm,1e-10)
    print(s,'fc common coefficient / row norm quantiles',
          np.round(np.quantile(ratio,[0,.1,.25,.5,.75,.9,1]),3))
    print(s,'fc head-weighted coefficient energies',
          np.round(np.quantile(rownorm*np.linalg.norm(H[:,ids],axis=0),[0,.1,.5,.9,1]),3))
    Z=Fc@np.linalg.cholesky(K+1e-8*np.eye(128))
    Z=np.concatenate([Z,b[ids,None]],axis=1)
    n=np.linalg.norm(Z,axis=1); C=Z@Z.T/n[:,None]/n[None,:]
    np.fill_diagonal(C,-1)
    print(s,'nearest incoming weight cosine',np.round(np.quantile(C.max(1),[0,.25,.5,.75,1]),3))
np.savez('/work/fc_geometry.npz',F=F,H=H,b=b,K=K,sc=sc)
