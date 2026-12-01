# WHY: Compare low-degree nonlinear functions of initial weight summaries against intact mean coefficients only.
import numpy as np
from itertools import product
S=np.load('/work/source.npz');I=np.load('/work/init.npz')
PD=np.load('/work/path_kernel_data.npz');WK=np.load('/work/weighted_path_kernels.npz')
g=np.array([0,1,3,4,5,7,8,9,11]);bad=np.array([2,6,10]);Y=PD['Y'];Ki=PD['Ki']
Z=np.column_stack([I['W1'][:,:48].sum(1),I['W1'][:,48:].sum(1)])
Z=Z/Z.std(0)
nonlin={'HRsquare':Z[:,[0]]**2,
        'STsquare':Z[:,[1]]**2,
        'product':Z[:,[0]]*Z[:,[1]],
        'quadratic':np.column_stack([Z[:,0]**2,Z[:,0]*Z[:,1],Z[:,1]**2]),
        'HRabs':np.abs(Z[:,[0]])}
Kn={}
for n,x in nonlin.items():
    x=x-x.mean(0);K=x@x.T;Kn[n]=K/(np.trace(K)/12)
templates={'mid':PD['templates'][38],'weighted':WK['kernels'][16]}
records=[];preds=[]
for tn,nn in product(templates,Kn):
 for mix,nonmix,alpha in product([.3,1,3],[.01,.1,.3,1,3,10],[.0001,.01,.1]):
    K=templates[tn]+mix*Ki+nonmix*Kn[nn]
    P=np.zeros((12,3))
    for j in g:
        gg=g[g!=j];n=len(gg)
        mat=np.block([[K[np.ix_(gg,gg)]+alpha*np.eye(n),np.ones((n,1))],[np.ones((1,n)),np.zeros((1,1))]])
        co=np.linalg.solve(mat,np.vstack([Y[gg],np.zeros((1,3))]))
        P[j]=np.r_[K[j,gg],1]@co
    e=P[g]-Y[g]
    records.append((np.mean(e[:,:2]**2),np.mean(e[:,0]**2),np.mean(e[:,1]**2),np.mean(e[:,2]**2),tn,nn,mix,nonmix,alpha))
    preds.append(P)
order=np.argsort([r[0] for r in records])
print('best nonlinear initial-summary models')
for ix in order[:20]:print(records[ix])
ix=order[0];r=records[ix]
print('best held-out parameter predictions\n',np.column_stack([g,Y[g],preds[ix][g]]))
K=templates[r[4]]+r[6]*Ki+r[7]*Kn[r[5]]
mat=np.block([[K[np.ix_(g,g)]+r[8]*np.eye(9),np.ones((9,1))],[np.ones((1,9)),np.zeros((1,1))]])
co=np.linalg.solve(mat,np.vstack([Y[g],np.zeros((1,3))]))
print('missing predicted DC, bias',np.column_stack([K[bad][:,g],np.ones(3)])@co)
np.savez('/work/nonlinear_kernels.npz',**Kn)
np.save('/work/nonlinear_records.npy',np.array(records,dtype=object),allow_pickle=True)
np.save('/work/nonlinear_predictions.npy',np.array(preds))
