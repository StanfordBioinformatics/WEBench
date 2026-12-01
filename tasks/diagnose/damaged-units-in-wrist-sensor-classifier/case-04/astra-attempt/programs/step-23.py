# WHY: Test residual interpolation between weight rows, with leave-one-row-out parameter reconstruction as the sole objective.
import numpy as np
S=np.load('/work/source.npz');SF=np.load('/work/expanded_spectral_features.npz')
PD=np.load('/work/path_kernel_data.npz');WK=np.load('/work/weighted_path_kernels.npz')
g=np.array([0,1,3,4,5,7,8,9,11]);F=SF['F']
names=['identity','Tfull','M']
kernels={'template':PD['templates'][38],'weighted':WK['kernels'][16],
         'initial':SF['F0'].reshape(12,-1)@SF['F0'].reshape(12,-1).T,
         'identity':np.eye(12)}
for n in kernels:kernels[n]/=np.trace(kernels[n])/12
records=[];predictions=[]
for kn,K in kernels.items():
 for constant in [0,.3,3]:
  K= kernels[kn]+constant*np.ones((12,12))
  for noise in [.001,.01,.1,1,10,100]:
   for prior in [.001,.1]:
    P=np.zeros_like(F)
    for j in g:
     gg=g[g!=j];n=len(gg)
     H=np.linalg.inv(K[np.ix_(gg,gg)]+noise*np.eye(n))
     predrow=K[j,gg]@H
     for band in [list(range(1,8)),list(range(8,48))]:
      for c in range(2):
       X=np.stack([SF[nm][gg][:,c,band] for nm in names],2)
       xt=np.stack([SF[nm][j,c,band] for nm in names],1)
       y=F[gg][:,c,band]
       scale=np.sqrt(np.mean(X**2,axis=(0,1))+1e-8)
       X=X/scale;xt=xt/scale
       gram=np.einsum('ikr,ij,jks->rs',X,H,X)
       rhs=np.einsum('ikr,ij,jk->r',X,H,y)
       co=np.linalg.solve(gram+prior*np.trace(H)*len(band)*np.eye(len(names)),rhs)
       residue=y-X@co
       P[j,c,band]=xt@co+predrow@residue
    e=P[g,:,1:]-F[g,:,1:]
    records.append((np.mean(np.sum(e**2,axis=(1,2))),kn,constant,noise,prior));predictions.append(P)
print('best residual interpolation models')
for ix in np.argsort([r[0] for r in records])[:20]:print(records[ix])
np.save('/work/residual_records.npy',np.array(records,dtype=object),allow_pickle=True)
np.save('/work/residual_predictions.npy',np.array(predictions))
