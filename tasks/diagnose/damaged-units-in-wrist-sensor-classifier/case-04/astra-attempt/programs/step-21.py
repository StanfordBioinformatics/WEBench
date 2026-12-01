# WHY: Evaluate weight-change-based path weighting, with all model selection scored against intact weights only.
import numpy as np
from itertools import product
S=np.load('/work/source.npz');I=np.load('/work/init.npz');PD=np.load('/work/path_kernel_data.npz')
g=np.array([0,1,3,4,5,7,8,9,11]);Y=PD['Y'];Ki=PD['Ki']
B=(S['W2']+I['W2'])/2
C=S['W3'];D=S['W4']-I['W4'];D-=D.mean(0)
m2s={'flat':np.ones(256),
     'dBrow':np.linalg.norm(S['W2']-I['W2'],axis=1),
     'dCcol':np.linalg.norm(S['W3']-I['W3'],axis=0),
     'Ccol':np.linalg.norm(S['W3'],axis=0)}
m3s={'flat':np.ones(256),
     'dCrow':np.linalg.norm(S['W3']-I['W3'],axis=1),
     'dDcol':np.linalg.norm(S['W4']-I['W4'],axis=0),
     'Dcol':np.linalg.norm(S['W4'],axis=0)}
specs=[];kernels=[]
for n2,n3,p in product(m2s,m3s,[.25,.5,1]):
    v2=m2s[n2]/np.median(m2s[n2]);v3=m3s[n3]/np.median(m3s[n3])
    for style in ['power','saturate']:
        if style=='power':v2p=v2**p;v3p=v3**p
        else:v2p=v2/(v2+p);v3p=v3/(v3+p)
        T=(D*v3p)@C@(B*v2p[:,None]);T-=T.mean(1,keepdims=True)
        K=T.T@T;K/=np.trace(K)/12
        kernels.append(K);specs.append((n2,n3,p,style))
records=[]
for ti,Kt in enumerate(kernels):
    for mix,alpha in product([.1,.3,1,3,10],[.0001,.01,.1]):
        K=Kt+mix*Ki
        pred=np.zeros((12,3))
        for j in g:
            gg=g[g!=j];n=len(gg)
            mat=np.block([[K[np.ix_(gg,gg)]+alpha*np.eye(n),np.ones((n,1))],[np.ones((1,n)),np.zeros((1,1))]])
            co=np.linalg.solve(mat,np.vstack([Y[gg],np.zeros((1,3))]))
            pred[j]=np.r_[K[j,gg],1]@co
        e=pred[g]-Y[g]
        records.append((np.mean(e[:,:2]**2),np.mean(e[:,0]**2),np.mean(e[:,1]**2),np.mean(e[:,2]**2),ti,mix,alpha))
print('best weighted-path DC reconstructions')
for ix in np.argsort(np.array(records)[:,0])[:20]:print(records[ix],specs[records[ix][4]])
np.savez('/work/weighted_path_kernels.npz',kernels=np.array(kernels),records=np.array(records))
np.save('/work/weighted_path_specs.npy',np.array(specs,dtype=object),allow_pickle=True)
