# WHY: Compare analytic gradient-direction models against first-layer weight statistics, without running a network.
import numpy as np
Z=np.load('/work/source_weights.npz'); P=np.load('/work/projection_geometry.npz'); J=np.load('/work/contrast_geometry.npz')
A=Z['fc1_w']; a=Z['fc1_b']; B=P['Bp']; Q=J['Q']
M=Z['mislabel_matrix']
pairs=np.argwhere(M>0)
E=np.array([B[t]-B[s] for s,t in pairs])
mu=E.mean(0); sd=np.sqrt(np.mean(E**2,axis=0))
meanA=A.mean(1)
C=Q@B
S=np.vstack([(C[0]-C[1])/np.sqrt(2),(C[0]+C[1]-2*C[2])/np.sqrt(6),C[6:]])
_,_,vh=np.linalg.svd(S,full_matrices=False)
Rmean=meanA-vh.T@(vh@meanA)
print('model, cosine with A row means, cosine after stable-contrast conditioning, inferred correction norm, bias coefficient')
for label,u in [('linear',mu),('sign',np.sign(mu))]+[
    (f'soft-rms-{x}',mu/np.sqrt(mu**2+x*np.maximum(sd**2-mu**2,0)+1e-12))
    for x in [0.02,0.05,0.1,0.25,0.5,1,2,10]]:
    u=u/np.linalg.norm(u)
    ur=u-vh.T@(vh@u); ur=ur/np.linalg.norm(ur)
    print(label,u@meanA/np.linalg.norm(meanA),ur@Rmean/np.linalg.norm(Rmean),
          (u@meanA)*np.sqrt(128),u@a)
print('Linear direction and row-mean diagnostic by quantile bins:')
order=np.argsort(mu)
for ids in np.array_split(order,8):
    print(mu[ids].mean(),meanA[ids].mean(),meanA[ids].std(),len(ids))
